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
"""Feature shards and the stream order both methods are fed — for every dataset.

A shard is one tracklet: `<features_dir>/<person>_<tracklet>.npz` (`data.datasets` names the
tracklets of each layout) with per-frame `osnet` (N, 512)
float16 L2-normalised MSMT17 descriptors, `kp_xy` (N, 17, 2), `kp_score` (N, 17), `det_score` (N)
and `frame_names` (N,) — written by `oc4reid.features.extract`.

The fed order is the paper's protocol (§4.1.1), shared by both methods so they see the same stream:
the tracklet keys sorted, cut to the first `max_tracklets` BEFORE shuffling (a partial run names a
fixed tracklet set, not a seed-dependent sample), permuted with `numpy.random.default_rng(seed)`;
the frames of each tracklet are then fed in order.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

N_JOINTS = 17
#: The camera in a frame name: Duke `0002_C1_F0002_D44167.jpg`, Market `0002_c1s1_000451_03.jpg`,
#: MARS `0001C1T0001F001.jpg`.
CAMERA = re.compile(r"[Cc](\d+)(?=[_sT])")


def id_of_key(key: str) -> str:
    """The ground-truth person id of a shard key: the part before the first `_` (`0002_2197`,
    `0002_c1s1`, `-1_c1s1`, `0001_C1T0001` -> `0002`, `0002`, `-1`, `0001`)."""
    return key.split("_")[0]


def tracklet_keys(features_dir: Path) -> list[str]:
    """Every complete shard's key, sorted (an interrupted extraction's `.tmp.npz` is skipped)."""
    return sorted(
        p.stem for p in Path(features_dir).glob("*.npz") if not p.name.endswith(".tmp.npz")
    )


def fed_order(features_dir: Path, seed: int, max_tracklets: int | None = None) -> list[str]:
    """The tracklet keys in the order they are streamed (see the module docstring)."""
    keys = tracklet_keys(features_dir)
    if not keys:
        raise FileNotFoundError(f"no feature shards in {features_dir}")
    if max_tracklets:
        keys = keys[:max_tracklets]
    rng = np.random.default_rng(seed)
    return [keys[i] for i in rng.permutation(len(keys))]


def frame_permutation(n_per, seed: int) -> np.ndarray:
    """A frame-level random order of a stream (`shuffle_frames`): the frames of all tracklets
    interleaved at random, so no two frames of a tracklet need follow each other. Seeded by the
    stream seed, independently of the tracklet order."""
    return np.random.default_rng([int(seed), 1]).permutation(int(np.sum(n_per)))


def load_casao_inputs(features_dir: Path, keys: list[str], kp_thresh: float):
    """Per tracklet: descriptors (float64, unit), visibility r = #keypoints >= kp_thresh / 17,
    frame count — the inputs of the paper's method (`run_table1.load_shards`)."""
    X, R, N = [], [], []
    for k in keys:
        z = np.load(Path(features_dir) / f"{k}.npz")
        x = z["osnet"].astype(np.float64)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        X.append(x)
        R.append((z["kp_score"] >= kp_thresh).sum(1) / N_JOINTS)
        N.append(len(x))
    return X, R, N


def load_frames(features_dir: Path, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """All frames of `keys` in order as one float32 unit-vector matrix, and the frames per
    tracklet.
    """
    feats = []
    for k in keys:
        x = np.load(Path(features_dir) / f"{k}.npz")["osnet"].astype(np.float32)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        feats.append(x)
    return np.concatenate(feats), np.array([len(x) for x in feats])


def camera_of_shard(features_dir: Path, key: str) -> str:
    """The camera of a tracklet, from its first frame name (see `CAMERA`)."""
    z = np.load(Path(features_dir) / f"{key}.npz")
    return CAMERA.search(str(z["frame_names"][0])).group(1)
