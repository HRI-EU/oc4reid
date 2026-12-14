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
"""Our method: online clustering with a short- and a long-term memory (paper, Section 3).

Every observation (a unit descriptor) is compared with every stored observation of the memory --
the medoids of earlier windows (long-term memory, LTM) and the observations of the current window
(short-term memory, STM) -- and takes the identity of the cluster of the most similar one if their
cosine reaches `tau_assign`; otherwise it opens a new cluster with a new identity (Eqs. 1-2). It is
then stored in the STM.

Every `window` observations, and once at the end of the stream, a consolidation runs:

1. **split** (Eqs. 3-5): every cluster with at least `n_min` stored observations and a dispersion
   (mean squared distance to its mean) of at least `v_min` is divided once around the two of its
   observations that maximise the summed similarity of every observation to the nearer one
   (k-medoids with two centres, PAM; at most `pam_candidates` candidates, the most central ones);
   each observation joins its nearer centre (ties stay with the first), the smaller side becomes a
   new cluster, and **both keep the identity**;
2. **compaction** (Eq. 6): every cluster is reduced to its medoid, the observation with the highest
   mean cosine to the other observations of the cluster; all others are deleted.

The ablation switches of Table 3 restrict what an observation is compared with, all else equal:
`match: obs` searches only the STM (the medoids stay stored and take part in the consolidation but
are never matched: no LTM); `match: medoid` searches one live medoid per cluster, recomputed as the
cluster changes (no STM); `v_min` above every possible dispersion switches the split off.

The settings of a run map onto these arguments: `consolidate_every` -> `window`,
`split_min_size` -> `n_min`, `split_variance_threshold` -> `v_min`, `match_rows` -> `match`.

The paper's numbers were produced with an earlier implementation of the same method. This module
reproduces it exactly on Market-1501 and MARS. On DukeMTMC-VideoReID 99.98 % of the observations
get the same identity: the earlier implementation estimated the medoid of clusters above 512
observations from 256 random samples, here it is always exact.
"""

from __future__ import annotations

import numpy as np

MATCH = ("all", "obs", "medoid")


class OursMemory:
    """The memory of our method. Feed observations in stream order with `assign`; call `finish`
    after the last one. Identities are consecutive integers from 0."""

    def __init__(
        self,
        tau_assign: float,
        window: int = 5000,
        n_min: int = 2,
        v_min: float = 0.05,
        pam_candidates: int = 64,
        match: str = "all",
        dim: int = 512,
    ) -> None:
        if match not in MATCH:
            raise ValueError(f"match {match!r}; expected one of {MATCH}")
        self.tau = float(tau_assign)
        self.window = int(window)
        self.n_min = int(n_min)
        self.v_min = float(v_min)
        self.pam_candidates = int(pam_candidates)
        self.match = match
        cap = 1024
        self.vec = np.zeros((cap, dim), np.float32)  # stored observations (unit vectors)
        self.cluster = np.zeros(cap, np.int64)  # their cluster
        self.order = np.zeros(cap, np.int64)  # their arrival index (the store's row order)
        self.in_window = np.zeros(cap, bool)  # stored since the last consolidation (STM)
        self.n = 0  # stored rows
        self.identity: list[int] = []  # cluster -> identity
        self.n_identities = 0
        self.seen = 0  # observations so far
        self.n_splits = 0
        self.n_consolidations = 0
        self._medoid: dict[int, int] = {}  # match: medoid -- cluster -> row of its live medoid
        self._dirty: set[int] = set()

    # --- assignment -----------------------------------------------------------------------------

    def _searchable(self) -> np.ndarray | None:
        """Rows an observation may be compared with (None: all stored rows)."""
        if self.match == "all":
            return None
        if self.match == "obs":
            return np.flatnonzero(self.in_window[: self.n])
        for c in self._dirty:  # match: medoid -- recompute the medoids of changed clusters
            rows = np.flatnonzero(self.cluster[: self.n] == c)
            if len(rows):
                v = self.vec[rows].astype(np.float64)
                self._medoid[c] = int(rows[int(np.argmax(v @ v.sum(axis=0)))])
            else:
                self._medoid.pop(c, None)
        self._dirty = set()
        return np.array(sorted(self._medoid.values()), dtype=np.int64)

    def assign(self, x: np.ndarray) -> int:
        """The identity of observation `x` (a unit vector) on arrival; stores it."""
        x = np.asarray(x, np.float32)
        rows = self._searchable()
        c = -1
        if self.n and (rows is None or len(rows)):
            cand = self.vec[: self.n] if rows is None else self.vec[rows]
            s = cand @ x
            k = int(np.argmax(s))
            if s[k] >= self.tau:
                c = int(self.cluster[k] if rows is None else self.cluster[rows[k]])
        if c < 0:  # a new cluster with a new identity
            c = len(self.identity)
            self.identity.append(self.n_identities)
            self.n_identities += 1
        self._store(x, c)
        self.seen += 1
        if self.seen % self.window == 0:
            self.consolidate()
        return self.identity[c]

    def _store(self, x: np.ndarray, c: int) -> None:
        if self.n == len(self.cluster):
            cap = 2 * self.n
            self.vec = np.resize(self.vec, (cap, self.vec.shape[1]))
            self.cluster, self.order, self.in_window = (
                np.resize(a, cap) for a in (self.cluster, self.order, self.in_window)
            )
        self.vec[self.n], self.cluster[self.n] = x, c
        self.order[self.n], self.in_window[self.n] = self.seen, True
        self.n += 1
        self._dirty.add(c)

    def finish(self) -> None:
        """The stream ends: a last consolidation (unless the last step just ran one)."""
        if self.seen % self.window:
            self.consolidate()

    # --- consolidation --------------------------------------------------------------------------

    def consolidate(self) -> None:
        n = self.n
        clusters = np.unique(self.cluster[:n])
        for c in clusters:  # 1. split, once per cluster of the snapshot
            rows = np.flatnonzero(self.cluster[:n] == c)
            minority = self._split(rows)
            if minority is not None:
                child = len(self.identity)
                self.identity.append(self.identity[c])  # the split keeps the identity
                self.cluster[minority] = child
                self.n_splits += 1
                self._dirty.update((int(c), child))
        keep = []  # 2. compaction: one medoid per cluster
        for c in np.unique(self.cluster[:n]):
            rows = np.flatnonzero(self.cluster[:n] == c)
            keep.append(rows[self._medoid_index(self.vec[rows])])
        keep = np.sort(np.array(keep, dtype=np.int64))
        m = len(keep)
        self.vec[:m], self.cluster[:m], self.order[:m] = (
            self.vec[keep],
            self.cluster[keep],
            self.order[keep],
        )
        self.in_window[:] = False
        self.n = m
        self.n_consolidations += 1
        self._medoid, self._dirty = {}, set(int(c) for c in self.cluster[:m])

    def _split(self, rows: np.ndarray) -> np.ndarray | None:
        """The rows of the smaller side if the cluster splits, else None."""
        k = len(rows)
        if k < self.n_min:
            return None
        V = self.vec[rows]
        if float(np.mean(np.sum((V - V.mean(axis=0)) ** 2, axis=1))) < self.v_min:
            return None
        U = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        S = U @ U.T
        top = self.pam_candidates
        cand = np.arange(k) if k <= top else np.argsort(-S.sum(1))[:top]
        best, pair = -np.inf, None
        for i, a in enumerate(cand[:-1]):
            rest = cand[i + 1 :]
            score = np.maximum(S[a][None, :], S[rest]).sum(axis=1)
            j = int(np.argmax(score))
            if score[j] > best:
                best, pair = float(score[j]), (int(a), int(rest[j]))
        if pair is None:
            return None
        a, b = pair
        side_b = S[b] > S[a]  # ties stay with a
        nb = int(side_b.sum())
        if nb == 0 or nb == k:
            return None
        return rows[side_b if nb <= k - nb else ~side_b]

    @staticmethod
    def _medoid_index(V: np.ndarray) -> int:
        """Index of the medoid: the highest mean cosine to the other observations (first wins).

        Computed pair by pair (float32 dot products, summed in double, in row order) because
        near-duplicate frames tie up to rounding: a matrix product rounds differently and picks
        another of them, which changes every later assignment. This order reproduces the paper's
        runs exactly; it costs O(n^2) Python steps per cluster, at consolidation only."""
        k = len(V)
        if k == 1:
            return 0
        rows = list(V)
        best, best_i = float("-inf"), 0
        for i in range(k):
            vi = rows[i]
            total = 0.0
            for j in range(k):
                if j != i:
                    total += float(np.dot(vi, rows[j]))
            mean = total / (k - 1)
            if mean > best:
                best, best_i = mean, i
        return best_i

    @property
    def stored(self) -> int:
        """Stored observations (after the last consolidation: the medoids)."""
        return self.n


def stream(X: np.ndarray, settings: dict, progress=None) -> tuple[np.ndarray, int]:
    """Assign every observation of `X` by our method.

    `X`: the stream, one unit descriptor per row (float32), in the order observed. `settings`
    (names as in config/config.yaml): `tau_assign`, `consolidate_every` (the window N_w),
    `split_min_size` (n_min), `split_variance_threshold` (v_min), `match_rows` (`all` | `obs` |
    `medoid`: the ablation switches). Returns each observation's identity on arrival and the
    number of stored observations at the end."""
    mem = OursMemory(
        tau_assign=float(settings["tau_assign"]),
        window=int(settings.get("consolidate_every", 5000)),
        n_min=int(settings.get("split_min_size", 2)),
        v_min=float(settings.get("split_variance_threshold", 0.05)),
        match=str(settings.get("match_rows") or "all"),
        dim=X.shape[1],
    )
    n = len(X)
    ident = np.empty(n, dtype=np.int64)
    for i in range(n):
        ident[i] = mem.assign(X[i])
        if progress is not None and ((i + 1) % 500 == 0 or i + 1 == n):
            progress(i + 1, n, f"{mem.n_identities} identities")
    mem.finish()
    return ident, mem.stored
