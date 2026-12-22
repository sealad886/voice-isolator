# Copyright 2026 Inworld AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Native MLX forward pass using the validated checkpoint parameter names."""

import math

import mlx.core as mx
import mlx.nn as nn

from inworld.voice_isolation import model
from inworld.voice_isolation import scan

_SCAN = mx.fast.metal_kernel(
    name="selective_scan",
    input_names=["u", "delta", "a", "b", "c", "d", "z", "carried"],
    output_names=["y", "last"],
    source="""
    const uint index = thread_position_in_grid.x;
    const uint batch = u_shape[0], frames = u_shape[1], channels = u_shape[2];
    const bool gated = true;
    """ + scan.METAL_BODY,
)


class Network:
    """Float32 Metal inference with per-stream state owned by the caller."""

    def __init__(self, network: model.VoiceIsolatorNetwork):
        self.config = network.config
        self.edges = network.edges
        self.weights = {
            key: mx.array(tensor.float().cpu().numpy())
            for key, tensor in network.state_dict().items()
        }
        mx.eval(self.weights)

    @staticmethod
    def fork(state: dict) -> dict:
        """Start a new attention lane with the current recurrent state."""
        return {k: v for k, v in state.items() if k.endswith("forward_blocks")}

    def _linear(self, x, name):
        bias = self.weights.get(name + ".bias")
        weight = self.weights[name + ".weight"].T
        return x @ weight if bias is None else mx.addmm(bias, x, weight)

    def _norm(self, x, name):
        return mx.fast.layer_norm(x, self.weights[name + ".weight"],
                                  self.weights[name + ".bias"], 1e-5)

    def _mamba(self, x, name, state=None):
        cfg = self.config
        frames = x.shape[1]
        u, z = mx.split(self._linear(x, name + ".in_proj"), 2, axis=-1)
        batch, _, channels = u.shape
        needed = cfg.mamba_conv - 1
        previous = state.get(name) if state is not None else None
        if previous is None:
            history = mx.pad(u, [(0, 0), (needed, 0), (0, 0)])
        else:
            history = mx.concatenate([previous[0], u], axis=1)
        kernel = self.weights[name + ".conv1d.weight"].swapaxes(1, 2)
        u = nn.silu(
            mx.conv1d(history, kernel, groups=channels) +
            self.weights[name + ".conv1d.bias"])
        rank = math.ceil(cfg.width / 16)
        dt, b, c = mx.split(self._linear(u, name + ".x_proj"),
                            [rank, rank + cfg.mamba_state],
                            axis=-1)
        delta = nn.softplus(self._linear(dt, name + ".dt_proj"))
        a = -mx.exp(self.weights[name + ".A_log"])
        y, last = _SCAN(
            inputs=[
                u, delta, a, b, c, self.weights[name + ".D"], z,
                previous[1] if previous else mx.zeros((1,))
            ],
            template=[("SCAN_STATE_COUNT", cfg.mamba_state),
                      ("SCAN_CAPACITY", cfg.mamba_state),
                      ("carrying", previous is not None)],
            grid=(batch * channels, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[u.shape, (batch, channels, cfg.mamba_state)],
            output_dtypes=[mx.float32, mx.float32])
        if state is not None:
            state[name] = (history[:, frames:], last)
        return self._linear(y, name + ".out_proj")

    def _recurrent(self, x, name, causal, state=None):
        result = self._mamba(x, name + ".forward_blocks", state) + x
        if name + ".backward_blocks.D" in self.weights:
            backward = mx.zeros_like(x) if causal else self._mamba(
                x[:, ::-1], name + ".backward_blocks")[:, ::-1] + x
            result = mx.concatenate([result, backward], axis=-1)
        return x + self._norm(self._linear(result, name + ".output_proj"),
                              name + ".norm")

    def _attention(self,
                   x,
                   name,
                   axis,
                   causal=False,
                   state=None,
                   cache_frames=0):
        cfg = self.config
        batch, frames, width = x.shape
        dim = width // cfg.num_heads
        normalized = self._norm(x, name + ".norm1")
        if axis == "time":
            qkv = self._linear(normalized, name + ".attn.qkv")
            proj, first, last = ".attn.proj", ".ffn.0", ".ffn.3"
        else:
            prefix = name + ".self_attn.in_proj_"
            qkv = mx.addmm(self.weights[prefix + "bias"], normalized,
                           self.weights[prefix + "weight"].T)
            proj, first, last = ".self_attn.out_proj", ".linear1", ".linear2"
        query, key, value = qkv.reshape(batch, frames, 3, cfg.num_heads,
                                        dim).transpose(2, 0, 3, 1, 4)
        own = value
        mask = None
        if axis == "time":
            if state is not None:
                if name in state:
                    keys, values = state[name]
                    key = mx.concatenate([keys, key], axis=2)
                    value = mx.concatenate([values, value], axis=2)
                state[name] = (key[:, :, -cache_frames:], value[:, :,
                                                                -cache_frames:])
            past = key.shape[2] - frames
            query = mx.fast.rope(query,
                                 dim,
                                 traditional=False,
                                 base=10000.,
                                 scale=1.,
                                 offset=past)
            key = mx.fast.rope(key,
                               dim,
                               traditional=False,
                               base=10000.,
                               scale=1.,
                               offset=0)
            if causal:
                mask = "causal"
                if 0 < cfg.attention_window_frames < key.shape[2]:
                    lag = mx.arange(past, past + frames)[:, None] - mx.arange(
                        key.shape[2])
                    mask = (lag >= 0) & (lag < cfg.attention_window_frames)
        out = mx.fast.scaled_dot_product_attention(query,
                                                   key,
                                                   value,
                                                   scale=dim**-0.5,
                                                   mask=mask)
        if cfg.exclusive_self_attention and cfg.exclusive_axes in ("both",
                                                                   axis):
            out = out - own * ((out * own).sum(-1, keepdims=True) / mx.maximum(
                (own * own).sum(-1, keepdims=True), 1e-6))
        x = x + self._linear(out.swapaxes(1, 2).reshape(x.shape), name + proj)
        hidden = self._linear(self._norm(x, name + ".norm2"), name + first)
        return x + self._linear(nn.gelu(hidden), name + last)

    def predict(self, spectrum: mx.array, position: int | None,
                state: dict | None, cache_frames: int) -> mx.array:
        """Return predictions [batch, bins, frames, 4] and advance state."""
        cfg = self.config
        causal = cfg.causal or (cfg.dual_mode and
                                position != len(cfg.lookahead_frames_choices))
        batch, _, frames = spectrum.shape
        bands = len(self.edges)
        components = mx.stack([spectrum.real, spectrum.imag],
                              axis=-1).swapaxes(1, 2)
        tokens = []
        for i, (start, end) in enumerate(self.edges):
            name = f"encoders.{i}"
            bins = components[:, :, start:end].reshape(batch, frames, -1)
            tokens.append(
                self._linear(self._norm(bins, name + ".0"), name + ".1"))
        features = mx.stack(tokens,
                            axis=1) + self.weights["band_embedding"][:, None]
        if position is not None:
            features = features + self.weights["lookahead_embedding.weight"][
                position]
        if cfg.mode_film:
            film = self.weights["mode_film.weight"][position].reshape(
                -1, 2, cfg.width)
        for i, kind in enumerate(cfg.block_types):
            name = f"blocks.{i}"
            time = features.reshape(batch * bands, frames, cfg.width)
            if kind == model.TRANSFORMER:
                time = self._attention(time, name + ".time_transformer", "time",
                                       causal, state, cache_frames)
            else:
                time = self._recurrent(time, name + ".time_mamba", causal,
                                       state)
            freq = time.reshape(batch, bands, frames,
                                cfg.width).swapaxes(1, 2).reshape(
                                    batch * frames, bands, cfg.width)
            if kind == model.TRANSFORMER:
                freq = self._attention(freq, name + ".band_transformer", "band")
            else:
                freq = self._recurrent(freq, name + ".freq_mamba", False)
            features = freq.reshape(batch, frames, bands,
                                    cfg.width).swapaxes(1, 2)
            if cfg.mode_film:
                features = features * (1 + film[i, 0]) + film[i, 1]
        scale, shift = mx.split(
            self._linear(mx.array([1., 0.]), "denoise_decoder.condition"), 2)
        features = features * (1 + scale) + shift
        outputs = []
        for i in range(bands):
            name = f"denoise_decoder.heads.{i}"
            x = self._norm(features[:, i], name + ".0")
            x = nn.gelu(self._linear(x, name + ".1"))
            outputs.append(
                self._linear(x, name + ".3").reshape(batch, frames, -1, 4))
        return mx.concatenate(outputs, axis=2).swapaxes(1, 2)
