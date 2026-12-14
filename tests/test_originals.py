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
"""Our baselines give the identities of the original memory code (dev/verify_originals.py): the
exemplar set as DeepSORT, the EMA template as JDE and StrongSORT, the Euclidean running mean as
COFC. Skipped without the original repositories or the extracted features."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("verify_originals", ROOT / "dev/verify_originals.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


@pytest.fixture(scope="module")
def stream():
    from oc4reid.cli.config import load_config
    from oc4reid.experiments.run import features_dir

    if not V.REPOS.exists():
        pytest.skip("original repositories not present")
    try:
        X = V.stream(features_dir(load_config(None), "market1501", "train"), 30)
    except (FileNotFoundError, KeyError):
        pytest.skip("Market-1501 features not extracted")
    return X


@pytest.mark.parametrize("tau", [0.7, 0.8])
def test_the_baselines_match_the_original_code(stream, tau):
    X = stream
    pairs = [
        (V.deepsort_exemplar(X, tau, 10),
         {"mode": "exemplar", "tau_assign": tau, "buffer_k": 10}),
        (V.jde_ema(X, tau, 0.9), {"mode": "ema", "tau_assign": tau, "ema_alpha": 0.9}),
        (V.strongsort_ema(X, tau, 0.9), {"mode": "ema", "tau_assign": tau, "ema_alpha": 0.9}),
        (V.cofc_mean(X, 2.0 + 2.0 * tau),
         {"mode": "mean", "tau_assign": tau, "distance": "euclidean"}),
    ]  # fmt: skip
    for theirs, settings in pairs:
        np.testing.assert_array_equal(theirs, V.ours(X, settings), err_msg=str(settings))
