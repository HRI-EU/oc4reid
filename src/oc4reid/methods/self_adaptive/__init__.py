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
"""The self-adaptive gallery of Casao et al. 2023 (Sensors 23:2662), re-implemented from the
paper: Eq. 1-3 in `classify.py`, the gallery (initialisation, unknown-data manager, memory
management) in `gallery.py`.
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np

from oc4reid.methods.self_adaptive.gallery import UNKNOWN, Params, SelfAdaptiveGallery


def make_params(settings: dict) -> Params:
    """`Params` (the published parameters) with `settings` applied; unknown names raise.

    `dbscan_eps` is unstated in the paper; unless set, it follows `epsilon` as 1 - epsilon (0.1 at
    the published epsilon 0.9)."""
    names = {f.name for f in fields(Params)}
    bad = sorted(set(settings) - names)
    if bad:
        raise ValueError(f"unknown self-adaptive parameter(s) {bad}; valid: {sorted(names)}")
    params = Params(**settings)
    if "dbscan_eps" not in settings:
        params.dbscan_eps = round(1.0 - params.epsilon, 6)
    return params


def stream(X: np.ndarray, settings: dict, progress=None, *, visibility: np.ndarray):
    """Assign every observation of `X` (float64 unit descriptors, in the order observed; its
    keypoint visibility ratio r in `visibility`) by the self-adaptive gallery.

    Returns each observation's class on arrival (-1: unknown; the gallery may relabel earlier
    observations later, but every method is scored on arrival) and the number of stored samples
    at the end."""
    g = SelfAdaptiveGallery(make_params(settings))
    n = len(X)
    arrival = np.empty(n, dtype=np.int64)
    for i in range(n):
        arrival[i] = g.observe(X[i], float(visibility[i]))
        if progress is not None and ((i + 1) % 500 == 0 or i + 1 == n):
            progress(i + 1, n, f"{len(g.classes)} classes")
    arrival[arrival == UNKNOWN] = -1
    return arrival, sum(len(c.sample_ids) for c in g.classes)
