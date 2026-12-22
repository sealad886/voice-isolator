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
"""MLX inference sharing the audio and window contracts with Torch."""

import warnings

import mlx.core as mx
import numpy as np
import torch

from inworld.voice_isolation import mlx_model
from inworld.voice_isolation import model as modeling
from inworld.voice_isolation import streaming

_CACHE_WARNING_BYTES = 4 * 1024**3


def _warn_if_cache_large() -> None:
    if mx.get_cache_memory() >= _CACHE_WARNING_BYTES:
        warnings.warn(
            "MLX is holding at least 4 GiB of reusable Metal buffers, which "
            "can increase memory pressure and slow streaming. In the Python "
            "process that runs inference, try calling "
            "mlx.core.set_cache_limit(2 * 1024**3) before loading the model. "
            "This affects all MLX workloads in the process. See the MLX "
            "setup in the Voice Isolator README. CLI users can pass "
            "--mlx-cache-limit-mib 2048.",
            RuntimeWarning,
        )


class Runtime:
    """One set of Metal weights shared by all streams of an isolator."""

    def __init__(self,
                 model: modeling.VoiceIsolatorNetwork,
                 cache_limit_mib: int | None = None) -> None:
        if cache_limit_mib is not None:
            mx.set_cache_limit(cache_limit_mib * 1024**2)
        self.model = model
        with mx.stream(mx.gpu):
            self.network = mlx_model.Network(model)

    @property
    def position(self) -> int | None:
        """The current checkpoint position for a new render or stream."""
        if self.model.config.lookahead_frames_choices:
            return int(self.model.lookahead_index)
        return None

    def enhance(self, audio: torch.Tensor, **windows) -> torch.Tensor:
        """Renders CPU audio in overlapping windows on Metal."""
        with mx.stream(mx.gpu):
            return self.model._render(  # pylint: disable=protected-access
                audio, windows.get("chunk_seconds"),
                windows.get("overlap_seconds"), False, self._render)[0]

    def _render(self, audio: torch.Tensor) -> torch.Tensor:
        spectrum = self.model.stft(audio)
        raw = self.network.predict(mx.array(spectrum.numpy()), self.position,
                                   None, 0)
        delta = self.model.correction(torch.from_numpy(np.array(raw)), spectrum)
        _warn_if_cache_large()
        return audio + self.model.istft(delta, audio.shape[-1])

    def stream(self, **kwargs) -> streaming.Stream:
        """Starts an independent stream at the selected position."""
        return _Stream(self, **kwargs)


class _Stream(streaming.Stream):
    """Shares framing, latency, overlap-add and sample accounting with Torch."""

    def __init__(self, runtime: Runtime, **kwargs) -> None:
        self.network = runtime.network
        self.position = runtime.position
        super().__init__(runtime.model, **kwargs)

    def _init_backend(self) -> None:
        self.states = {}

    def _run_block(self, spectra: torch.Tensor) -> torch.Tensor:
        with mx.stream(mx.gpu):
            spectrum = mx.array(spectra.permute(1, 2, 0).numpy())
            frames = spectra.shape[0]
            if self.window_frames:
                first = self._frames % self.window_frames
                if first == self.window_frames - self.crossfade_frames:
                    self.states_b = self.network.fork(self.states)
            raw = self.network.predict(spectrum, self.position, self.states,
                                       self.cache_frames)
            if self.states_b is not None:
                other = self.network.predict(spectrum, self.position,
                                             self.states_b, self.cache_frames)
                start = first - self.window_frames + self.crossfade_frames + 1
                weight = mx.arange(
                    start, start + frames,
                    dtype=mx.float32)[:, None] / self.crossfade_frames
                raw = raw * (1 - weight) + other * weight
                if first + frames == self.window_frames:
                    self.boundaries.append(self._frames + frames)
                    self.states, self.states_b = self.states_b, None
            mx.eval(raw, self.states, self.states_b or {})
            output = torch.from_numpy(np.array(raw)).permute(2, 0, 1, 3)
            _warn_if_cache_large()
            return output
