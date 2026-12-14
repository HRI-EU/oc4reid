#
#  BSD 3-Clause License
#
#  Copyright (c) 2025, Honda Research Institute Europe GmbH
#  All rights reserved.
#
#  Redistribution and use in source and binary forms, with or without
#  modification, are permitted provided that the following conditions are met:
#
#  1. Redistributions of source code must retain the above copyright notice, this
#     list of conditions and the following disclaimer.
#
#  2. Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#
#  3. Neither the name of the copyright holder nor the names of its
#     contributors may be used to endorse or promote products derived from
#     this software without specific prior written permission.
#
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
#  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
#  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
#  SPDX-License-Identifier: BSD-3-Clause
#
"""Shared fixtures. Offline, no network, no keys.

Real input data is the fixture corpus: put it under ``tests/data/`` and expose it from here, and
let every test work on a copy so the corpus stays read-only by convention.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def make_shards(d: Path, seed: int = 0, n_ids: int = 2) -> Path:
    """Duke-style shards: 4 tracklets of 10 frames, identities as unit vectors around one direction
    each."""
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    centres = {f"{i + 1:04d}": rng.normal(size=512) for i in range(n_ids)}
    for t, pid in enumerate([*centres, *centres][:4]):
        key, n = f"{pid}_{t + 1:04d}", 10
        x = centres[pid] + 0.3 * rng.normal(size=(n, 512))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        np.savez(
            d / f"{key}.npz",
            osnet=x.astype(np.float16),
            kp_xy=np.zeros((n, 17, 2), np.float32),
            kp_score=rng.uniform(0, 1, size=(n, 17)).astype(np.float32),
            det_score=np.ones(n, np.float32),
            frame_names=np.array([f"{pid}_C1_F{i:04d}_X{t}.jpg" for i in range(n)]),
            pose_min_size=np.int32(256),
        )
    return d


@pytest.fixture
def shards(tmp_path: Path) -> Path:
    return make_shards(tmp_path / "shards")
