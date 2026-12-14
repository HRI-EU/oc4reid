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
"""An appearance-only adaptation of HMP (Zhang et al., Electronics 15:2357, 2026).

HMP, "Hierarchical Multi-Prototype Appearance Memory", is a module for online multi-object
tracking. Per track it keeps a long memory of at most M EMA prototypes (several appearance
modes) and a short FIFO queue of the S most recent reliable observations; a joint reliability
score decides what is written where; association runs in two stages, the long memory first
(frozen), the short queue only for what is left. Adapted to our task -- an empty-start gallery,
one decision per observation, appearance only -- as follows (paper defaults unless stated):

- distances are cosine distances `d = 1 - cos` (Eq. 4);
- **Stage 1**: the identity with the nearest long-term prototype (Eq. 6) is chosen if its cosine
  reaches `tau_assign` (ours, tuned like every method's threshold);
- **Stage 2**, otherwise: the identity with the nearest short-queue entry (Eq. 8) is chosen if
  that entry's cosine reaches `tau_assign`, beats the identity's long distance by `delta_adv`
  (Eq. 20) and is unambiguous: the second-best identity's short distance is at least `tau_gap`
  further (Eq. 21, over identities instead of over detections); else a new identity, whose long
  memory and queue start with the observation;
- **reliability**: only the appearance term, `r = sigmoid((tau_a - d_L) / kappa_a)` (Eq. 9) -- no
  motion (Eq. 10-11) and no detector confidence (Eq. 12) exist here;
- **writing** after an assignment: the long memory if `r >= eta_L` (Eq. 14), updating only the
  nearest prototype with step `eta_max * r` and renormalising (Eq. 15-17); the queue if
  `r >= eta_S` (Eq. 18), the oldest entry leaving when full;
- **prototypes**: a new one is spawned when `r >= eta_L` and the pre-update long distance exceeds
  `tau_spawn`; a full bank first evicts the prototype with the lowest value `a_sup * support +
  a_freq * recent use - a_idle * idle time` (Eq. 19, each normalised to [0, 1] within the
  identity); two prototypes closer than `tau_merge` are merged, weighted by support.

The stored vectors -- prototypes (synthetic) and queue entries (observations) -- are what
`stored_pct` counts. Output as the centroid baselines (`identities.npz`).
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from threadpoolctl import threadpool_limits

#: The paper's defaults (Sec. 4, implementation details); the motion and detection-quality terms
#: have no counterpart here.
DEFAULTS = {
    "max_prototypes": 3, "queue_size": 6, "eta_L": 0.75, "eta_S": 0.25, "eta_max": 0.10,
    "tau_a": 0.30, "kappa_a": 0.05, "delta_adv": 0.05, "tau_gap": 0.08, "tau_spawn": 0.20,
    "tau_merge": 0.08, "a_sup": 1.00, "a_freq": 0.50, "a_idle": 0.30,
}  # fmt: skip


class _Bank:
    """Rows of unit vectors with their owner identity, grown and compacted as needed."""

    def __init__(self, d: int):
        self.vec = np.zeros((1024, d), np.float32)
        self.owner = np.full(1024, -1, np.int64)
        self.n = 0
        self.dead = 0

    def add(self, x: np.ndarray, owner: int) -> int:
        if self.n == len(self.owner):
            cap = 2 * len(self.owner)
            self.vec = np.resize(self.vec, (cap, self.vec.shape[1]))
            self.owner = np.concatenate([self.owner, np.full(cap - self.n, -1, np.int64)])
        self.vec[self.n], self.owner[self.n] = x, owner
        self.n += 1
        return self.n - 1

    def kill(self, r: int) -> None:
        self.owner[r] = -1
        self.dead += 1

    def nearest(self, x: np.ndarray, n_ids: int) -> np.ndarray:
        """Per identity, the cosine distance to its nearest live row (inf without one)."""
        best = np.full(n_ids, np.inf)
        live = self.owner[: self.n] >= 0
        if live.any():
            d = 1.0 - self.vec[: self.n][live] @ x
            np.minimum.at(best, self.owner[: self.n][live], d)
        return best

    def compact(self, rows_of: list) -> None:
        """Drop dead rows (when they are most of the bank); `rows_of` follows the move."""
        if self.dead < max(4096, self.n // 2):
            return
        keep = np.flatnonzero(self.owner[: self.n] >= 0)
        where = np.full(self.n, -1, np.int64)
        where[keep] = np.arange(len(keep))
        self.vec[: len(keep)] = self.vec[keep]
        self.owner[: len(keep)] = self.owner[keep]
        self.owner[len(keep) : self.n] = -1
        self.n, self.dead = len(keep), 0
        for rows in rows_of:
            for i, r in enumerate(rows):
                rows[i] = int(where[r])


def stream(X: np.ndarray, settings: dict, progress=None) -> tuple[np.ndarray, int]:
    """Assign every observation of `X` by the HMP adaptation.

    `X`: the stream, one unit descriptor per row (float32), in the order observed. Returns each
    observation's identity on arrival and the number of stored vectors at the end."""
    p = {**DEFAULTS, **{k: v for k, v in settings.items() if k in DEFAULTS}}
    tau = float(settings["tau_assign"])
    M, S = int(p["max_prototypes"]), int(p["queue_size"])
    n, d = X.shape

    long, short = _Bank(d), _Bank(d)
    protos: list[list[int]] = []  # per identity: its prototype rows in `long`
    stats: list[list[list[float]]] = []  # per prototype: [support, recent use, last access]
    queue: list[deque] = []  # per identity: its queue rows in `short`, oldest first
    ident = np.empty(n, dtype=np.int64)

    def reliability(dist: float) -> float:
        return 1.0 / (1.0 + math.exp(-(p["tau_a"] - dist) / p["kappa_a"]))

    def new_identity(x: np.ndarray, t: int) -> int:
        j = len(protos)
        protos.append([long.add(x, j)])
        stats.append([[1.0, 1.0, float(t)]])
        queue.append(deque([short.add(x, j)]))
        return j

    def evict(j: int, t: int) -> None:
        st = np.array(stats[j])
        sup = st[:, 0] / max(st[:, 0].max(), 1e-12)
        freq = st[:, 1] / max(st[:, 1].max(), 1e-12)
        idle = (t - st[:, 2]) / max((t - st[:, 2]).max(), 1e-12)
        v = p["a_sup"] * sup + p["a_freq"] * freq - p["a_idle"] * idle
        m = int(np.argmin(v))
        long.kill(protos[j].pop(m))
        stats[j].pop(m)

    def merge(j: int) -> None:
        while len(protos[j]) > 1:
            P = long.vec[protos[j]]
            dist = 1.0 - P @ P.T
            np.fill_diagonal(dist, np.inf)
            a, b = np.unravel_index(int(np.argmin(dist)), dist.shape)
            if dist[a, b] >= p["tau_merge"]:
                return
            sa, sb = stats[j][a][0], stats[j][b][0]
            v = (sa * P[a] + sb * P[b]) / (sa + sb)
            long.vec[protos[j][a]] = v / max(float(np.linalg.norm(v)), 1e-12)
            stats[j][a] = [
                sa + sb,
                stats[j][a][1] + stats[j][b][1],
                max(stats[j][a][2], stats[j][b][2]),
            ]
            long.kill(protos[j].pop(b))
            stats[j].pop(b)

    def write(j: int, x: np.ndarray, d_long: float, t: int) -> None:
        r = reliability(d_long)
        for st in stats[j]:
            st[1] *= 0.9  # recent use fades
        if r >= p["eta_L"]:
            P = long.vec[protos[j]]
            m = int(np.argmax(P @ x))
            lam = p["eta_max"] * r
            v = (1.0 - lam) * P[m] + lam * x
            long.vec[protos[j][m]] = v / max(float(np.linalg.norm(v)), 1e-12)
            stats[j][m][0] += 1.0
            stats[j][m][1] += 1.0
            stats[j][m][2] = float(t)
            if d_long > p["tau_spawn"]:  # a new appearance mode
                if len(protos[j]) >= M:
                    evict(j, t)
                protos[j].append(long.add(x, j))
                stats[j].append([1.0, 1.0, float(t)])
            merge(j)
        if r >= p["eta_S"]:
            queue[j].append(short.add(x, j))
            if len(queue[j]) > S:
                short.kill(queue[j].popleft())

    with threadpool_limits(limits=1):  # single-threaded, like every method compared
        for i in range(n):
            x = X[i]
            j = -1
            if protos:
                d_long = long.nearest(x, len(protos))
                b = int(np.argmin(d_long))
                if 1.0 - d_long[b] >= tau:  # Stage 1: the long memory
                    j = b
                else:  # Stage 2: the short queue, conservatively
                    d_short = short.nearest(x, len(protos))
                    order = np.argsort(d_short)[:2]
                    c = int(order[0])
                    gap = (d_short[order[1]] - d_short[c]) if len(order) > 1 else np.inf
                    if (1.0 - d_short[c] >= tau and d_short[c] + p["delta_adv"] < d_long[c]
                            and gap >= p["tau_gap"]):  # fmt: skip
                        j = c
            if j < 0:
                j = new_identity(x, i)
            else:
                write(j, x, float(d_long[j]), i)
            ident[i] = j
            if i % 5000 == 4999:
                long.compact(protos)
                short.compact(queue)
            if progress is not None and ((i + 1) % 500 == 0 or i + 1 == n):
                progress(i + 1, n, f"{len(protos)} identities")
    return ident, int((long.owner[: long.n] >= 0).sum() + (short.owner[: short.n] >= 0).sum())
