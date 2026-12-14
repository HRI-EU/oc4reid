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
"""The exemplar-set baseline after DeepSORT (Wojke et al., ICIP 2017).

Every identity keeps its last `buffer_k` members (a bounded history of its descriptors). An
observation is assigned to the identity with the most similar stored member (the maximum cosine,
not the cosine to a mean) if that reaches `tau_assign`, else it founds a new identity; it then
replaces the identity's oldest member once the buffer is full. DeepSORT also gates by motion and
confirms tracks after a few frames; here, as for every method compared, appearance only and an
answer at every observation. The stored members are what `stored_pct` counts.
"""

from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits


def stream(X: np.ndarray, settings: dict, progress=None) -> tuple[np.ndarray, int]:
    """Assign every observation of `X` by the exemplar-set baseline.

    `X`: the stream, one unit descriptor per row (float32), in the order observed. Returns each
    observation's identity on arrival and the number of stored vectors at the end."""
    tau = float(settings["tau_assign"])
    k = int(settings["buffer_k"])
    if k < 1:
        raise ValueError(f"buffer_k must be >= 1, got {k}")
    n, d = X.shape

    cap = 4096
    rows = np.zeros((cap, d), np.float32)  # every stored member, wherever its identity is
    owner = np.full(cap, -1, np.int64)
    used = 0
    slots: list[list[int]] = []  # per identity: its rows, oldest first
    ident = np.empty(n, dtype=np.int64)

    with threadpool_limits(limits=1):  # single-threaded, like every method compared
        for i in range(n):
            x = X[i]
            j = -1
            if used:
                sims = rows[:used] @ x
                best = np.full(len(slots), -np.inf, np.float32)
                np.maximum.at(best, owner[:used], sims)
                b = int(np.argmax(best))
                if best[b] >= tau:
                    j = b
            if j < 0:
                j = len(slots)
                slots.append([])
            if len(slots[j]) < k:  # a free place: a new row
                if used == cap:
                    cap *= 2
                    rows = np.resize(rows, (cap, d))
                    owner = np.concatenate([owner, np.full(cap - len(owner), -1, np.int64)])
                rows[used], owner[used] = x, j
                slots[j].append(used)
                used += 1
            else:  # full: the oldest member's row takes the observation
                r = slots[j].pop(0)
                rows[r] = x
                slots[j].append(r)
            ident[i] = j
            if progress is not None and ((i + 1) % 500 == 0 or i + 1 == n):
                progress(i + 1, n, f"{len(slots)} identities")
    return ident, int(used)
