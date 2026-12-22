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
"""Check Metal predictions before audio reconstruction or look-ahead."""

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("fixture",
                         ["dual_model", "windowed_model", "offline_model"])
def test_predict(request, fixture):
    """Split causal blocks must match a whole PyTorch forward."""
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    if not mx.metal.is_available():
        pytest.skip("MLX Metal unavailable")
    # pylint: disable-next=import-outside-toplevel
    from inworld.voice_isolation import mlx_model
    network = request.getfixturevalue(fixture)
    if network.config.dual_mode:
        network.set_lookahead(0)
    choices = network.config.lookahead_frames_choices
    position = int(network.lookahead_index) if choices else None
    spectrum = torch.randn(2,
                           network.config.n_fft // 2 + 1,
                           15,
                           dtype=torch.complex64)
    with torch.inference_mode():
        expected = network.denoise_decoder(network.features(spectrum))

    backend = mlx_model.Network(network)
    state = None if network.offline else {}
    blocks = [spectrum] if network.offline else spectrum.split([1, 7, 3, 4],
                                                               dim=-1)
    cache = network.config.attention_window_frames or spectrum.shape[-1]
    predictions = [
        backend.predict(mx.array(block.numpy()), position, state, cache)
        for block in blocks
    ]

    np.testing.assert_allclose(np.asarray(mx.concatenate(predictions, axis=2)),
                               expected.numpy(),
                               atol=1e-5,
                               rtol=1e-4)
