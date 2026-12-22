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
"""MLX audio renders against the same weights and framing on CPU."""

import warnings

import pytest
import torch

from inworld.voice_isolation import isolator

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
mlx_runtime = pytest.importorskip("inworld.voice_isolation.mlx_runtime")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(),
                                reason="MLX needs Metal")


def test_chunked_offline(dual_model):
    audio = torch.randn(2107)
    windows = dict(chunk_seconds=0.03, overlap_seconds=0.01)
    cpu = isolator.VoiceIsolator(dual_model, device="cpu", offline_passes=2)
    mlx = isolator.VoiceIsolator(dual_model, device="mlx", offline_passes=2)

    expected = cpu.isolate(audio, 48000, **windows)
    actual = mlx.isolate(audio, 48000, **windows)

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("window", [0, 13])
def test_batched_stream(windowed_model, window):
    audio = torch.randn(2, 537)
    audio[0, 309:] = 0
    options = dict(mode="streaming",
                   lookahead_frames=2,
                   cache_frames=6,
                   window_frames=window,
                   crossfade_frames=4)
    streams = [
        isolator.VoiceIsolator(windowed_model, device=device,
                               **options).stream(lengths=[309, 537])
        for device in ("cpu", "mlx")
    ]

    for samples in audio.split(113, dim=1):
        expected, actual = [session.push(samples) for session in streams]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    expected, actual = [session.flush() for session in streams]

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert streams[0].boundaries == streams[1].boundaries


@pytest.mark.parametrize("cache_gib", [2, 4])
def test_cache_warning(monkeypatch, cache_gib):
    monkeypatch.setattr(mx, "get_cache_memory", lambda: cache_gib * 1024**3)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("default")
        mlx_runtime._warn_if_cache_large()  # pylint: disable=protected-access
        mlx_runtime._warn_if_cache_large()  # pylint: disable=protected-access

    assert len(seen) == (cache_gib >= 4)
    if seen:
        assert "mlx.core.set_cache_limit(2 * 1024**3)" in str(seen[0].message)


def test_cache_limit_applied_before_metal_weights(monkeypatch, dual_model):
    calls = []
    monkeypatch.setattr(mx, "set_cache_limit", calls.append)
    monkeypatch.setattr(mlx_runtime.mlx_model, "Network",
                        lambda _: calls.append("weights"))

    isolator.VoiceIsolator(dual_model, device="mlx", mlx_cache_limit_mib=2048)
    isolator.VoiceIsolator(dual_model, device="mlx")

    assert calls == [2 * 1024**3, "weights", "weights"]


def test_invalid_constructor_leaves_cache_limit_unchanged(
        monkeypatch, dual_model):
    calls = []
    monkeypatch.setattr(mx, "set_cache_limit", calls.append)

    with pytest.raises(ValueError, match="block_frames"):
        isolator.VoiceIsolator(dual_model,
                               device="mlx",
                               block_frames=0,
                               mlx_cache_limit_mib=2048)

    assert not calls
