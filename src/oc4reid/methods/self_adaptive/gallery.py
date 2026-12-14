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
"""Self-adaptive gallery construction, Casao et al. 2023 (Sensors 23:2662), §3.3–§3.5.

Transcribed from the paper's full text. Eq. 1–3 live in `classify.py`.

§3.3.1  Initialization: candidate-classes B; the first sample opens B_1; a new sample joins the
        candidate-class holding the descriptor with the highest cosine similarity if that similarity
        is > ε, else opens a new candidate-class; a candidate-class of size l becomes a
        person-class; once Q person-classes exist the general regime (Eq. 1–3) takes over.
§3.4    Unknown Data Manager: rejected samples pass a quality filter r ≥ 0.5, are clustered
        periodically with DBSCAN; a cluster of size ≥ l is a potential class C_w;
        Eq. 4   D(C_w, C) = min_{C_i ∈ C} min_{x_j ∈ C_i, x ∈ C_w} (1 − xᵀ x_j), approximated
                over the k most frequent classes among the k-nearest centroids of every x ∈ C_w;
        D > α → new class, else merge into the class holding the closest sample.
§3.5    Gallery optimisation:
        Eq. 5   D_i(x) = min_{x_j ∈ C_i \\ x} (1 − xᵀ x_j)            (intra-class diversity of x)
        Eq. 6   D(C_i) = min_{x_j ≠ x_k ∈ C_i} (1 − x_jᵀ x_k)         (diversity of the class)
        Eq. 7   a classified sample is stored only if D_i(x_q) ≥ D(C_i)
        Eq. 8   H(x) = −Σ_i p_i(x) log p_i(x)                          (entropy over the N classes)
        Eq. 10  x* = argmax_{x ∈ C_i} ( γ · H(x)/log(1/N) − (1−γ) · D_i(x) )
                dropped when |C_i| > m

Every choice the paper leaves open is a named `Params` field with a `# unstated` comment.

Storage: each class keeps its samples in a preallocated array with a fill count, a cached
pairwise-similarity matrix (Eq. 5–7 read it instead of recomputing X Xᵀ), and a cached centroid
recomputed only after its own samples change; the gallery keeps the stacked centroid matrix and
refreshes only the rows whose class changed. Eq. 10 evaluates Eq. 8 for all stored samples in one
matrix product. The arithmetic per quantity is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import DBSCAN

from oc4reid.methods.self_adaptive.classify import (
    accept,
    class_probabilities,
    weighted_centroid,
)

UNKNOWN = -1
STATS_KEYS = (
    "accepted",
    "quarantined",
    "filtered_r",
    "pool_discarded",
    "clustered",
    "merged",
    "spawned",
)


@dataclass
class Params:
    epsilon: float = 0.9  # §3.3.1 initialization similarity threshold
    upsilon: float = 0.1  # Eq. 1 temperature
    k: int = 3  # §3.4 k-nearest centroids
    alpha: float = 0.1  # §3.4 distance threshold for a new class
    Q: int = 20  # §3.3.1 person-classes needed to enter the general regime
    gamma: float = 0.6  # Eq. 10 weight
    tau: float = 2.0  # Eq. 3 expansion threshold
    # minimum class size (initialization and clustering); `l` is the paper's symbol
    l: int = 20  # noqa: E741
    m: int = 50  # memory budget per class
    quality_min_r: float = 0.5  # §3.4 quality filter
    renormalize: bool = False  # re-normalise the Eq. 2 centroid?  unstated
    # unstated in the paper; default = 1 − ε on cosine distance (`run.make_params` keeps it
    # coupled to epsilon unless set explicitly)
    dbscan_eps: float = 0.1
    dbscan_min_samples: int = 5  # unstated in the paper; default = sklearn's default
    cluster_period: int = (
        100  # unstated ("periodically"); default = every 100 samples entering the pool
    )
    unknown_pool_max: int = 5000  # unstated; default = keep the 5000 most recent unknowns
    # Eq. 10 as printed divides by log(1/N) < 0; default = H/log N ∈ [0,1] as the prose says
    entropy_sign_literal: bool = False
    diversity_filter_on_merge: bool = (
        False  # unstated whether Eq. 7 gates a §3.4 merge; default = no, Eq. 10 alone enforces m
    )
    init_compares_promoted: bool = (
        True  # unstated whether promoted classes still take samples by ε during init; default = yes
    )
    # Audit instrument: alternative READINGS of Eq. 4 (the printed form is the min over
    # cluster-sample × stored-sample pairs of the cosine distance — the defaults). Not the paper's
    # method when changed. `merge_log` records every cluster→gallery comparison (no behaviour
    # change).
    merge_compare: str = (
        "min_sample"  # min_sample (printed) | centroid (cluster mean vs class centroid)
    )
    merge_distance: str = (
        "cosine"  # cosine (1 − cos, printed) | euclid_unit (‖a − b‖ on unit vectors)
    )
    merge_log: bool = False
    # Fig. 6 baselines (§4.3, ledger row 39), NOT the paper's method when changed: which sample
    # leaves
    # a full class. `ours` = Eq. 7 gate + Eq. 10 drop (the defaults, untouched). `uniform` = store
    # only
    # every U-th accepted sample and drop the OLDEST when over budget; `random` = store every
    # accepted
    # sample and drop a uniformly-random stored index (rng seeded by `memory_seed`). Neither applies
    # Eq. 7.
    memory_rule: str = "ours"  # ours | uniform | random
    uniform_U: int = 5
    memory_seed: int = 0
    # audit bookkeeping only: cumulative event counters, no behaviour change
    stats: bool = False


@dataclass
class GalleryClass:
    cid: int
    sample_ids: list = field(default_factory=list)
    init_sample_ids: list = field(
        default_factory=list
    )  # §4.1.1: the GT-ID of a class is the mode over these
    # 'init' (bootstrap candidate) | 'udm' (Unknown Data Manager spawn); audit bookkeeping only
    born: str = ""
    n: int = 0  # stored samples (fill count of the arrays below)
    _X: np.ndarray | None = None  # (cap, d) stored descriptors (unit vectors)
    _r: np.ndarray | None = None  # (cap,) their visibility ratios
    _S: np.ndarray | None = None  # (cap, cap) pairwise xᵀx of the stored samples
    _cent: np.ndarray | None = None
    _cent_renorm: bool | None = None
    _ver: int = 0  # bumped on every change; caches compare against it
    _cent_ver: int = -1
    _owner: object = None  # the gallery whose centroid matrix holds this class
    _slot: int = -1  # its row in that matrix

    def _touch(self) -> None:
        self._ver += 1
        if self._owner is not None:
            self._owner._dirty.add(self._slot)

    @property
    def x(self) -> np.ndarray:
        return self.X()

    @property
    def r(self) -> np.ndarray:
        return self._r[: self.n] if self._r is not None else np.empty(0)

    def X(self) -> np.ndarray:
        return self._X[: self.n] if self._X is not None else np.empty((0, 0))

    def append(self, x: np.ndarray, r: float, sid: int) -> None:
        if self._X is None:
            cap = 64
            self._X = np.empty((cap, x.shape[0]))
            self._r = np.empty(cap)
            self._S = np.empty((cap, cap))
        elif self.n == self._X.shape[0]:
            cap = 2 * self.n
            X, r_, S = self._X, self._r, self._S
            self._X = np.empty((cap, X.shape[1]))
            self._X[: self.n] = X[: self.n]
            self._r = np.empty(cap)
            self._r[: self.n] = r_[: self.n]
            self._S = np.empty((cap, cap))
            self._S[: self.n, : self.n] = S[: self.n, : self.n]
        n = self.n
        self._X[n] = x
        self._r[n] = float(r)
        s = self._X[:n] @ x
        self._S[n, :n] = s
        self._S[:n, n] = s
        self._S[n, n] = float(x @ x)
        self.sample_ids.append(sid)
        self.n = n + 1
        self._touch()

    def delete(self, j: int) -> None:
        n = self.n
        self._X[j : n - 1] = self._X[j + 1 : n]
        self._r[j : n - 1] = self._r[j + 1 : n]
        S = self._S
        S[j : n - 1, :n] = S[j + 1 : n, :n]
        S[: n - 1, j : n - 1] = S[: n - 1, j + 1 : n]
        del self.sample_ids[j]
        self.n = n - 1
        self._touch()

    def centroid(self, renormalize: bool) -> np.ndarray:
        if self._cent_ver != self._ver or self._cent_renorm != renormalize:
            self._cent = weighted_centroid(self.X(), self.r, renormalize)
            self._cent_ver, self._cent_renorm = self._ver, renormalize
        return self._cent

    def diversity(self) -> float:
        """Eq. 6 from the cached similarities (see `class_diversity`)."""
        if self.n < 2:
            return 0.0
        S = self._S[: self.n, : self.n].copy()
        np.fill_diagonal(S, -np.inf)
        return float(1.0 - S.max())


def cos_dist(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """1 − aᵀ b for every row b of B (unit vectors)."""
    return 1.0 - B @ a


def sample_diversity(x: np.ndarray, others: np.ndarray) -> float:
    """Eq. 5. `others` excludes x. Undefined for an empty set → +inf (a lone sample is maximally
    diverse).
    """
    if len(others) == 0:
        return float("inf")
    return float(cos_dist(x, others).min())


def class_diversity(X: np.ndarray) -> float:
    """Eq. 6. Undefined below two samples → 0 (nothing to be redundant with, so Eq. 7 always
    passes).
    """
    if len(X) < 2:
        return 0.0
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    return float(1.0 - S.max())


def entropy(p: np.ndarray) -> float:
    """Eq. 8 (natural log; 0·log 0 = 0)."""
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


class SelfAdaptiveGallery:
    def __init__(self, params: Params | None = None):
        self.p = params or Params()
        self.classes: list[GalleryClass] = []
        self.merge_log_rows: list[dict] = []
        self.candidates: list[GalleryClass] = []  # §3.3.1 candidate-classes not yet of size l
        self.assignments: list[int] = []  # per sample: class id or UNKNOWN
        self.pool_x: list[np.ndarray] = []  # unknown pool (§3.4)
        self.pool_r: list[float] = []
        self.pool_ids: list[int] = []
        self._pool_arrivals = 0
        self.stats = {k: 0 for k in STATS_KEYS}  # audit counters (only updated when p.stats)
        self._uniform_count: dict[
            int, int
        ] = {}  # Fig. 6 Uniform: accepted-sample counter per class
        self._memory_rng = np.random.default_rng(self.p.memory_seed)  # Fig. 6 Random
        self._next_cid = 0
        self.n_seen = 0
        self._C: np.ndarray | None = None  # stacked centroids, row i = classes[i]
        self._C_n = 0  # rows registered so far (classes only ever append)
        self._dirty: set[int] = set()  # rows whose class changed since they were computed

    # ------------------------------------------------------------------ public
    @property
    def in_general_regime(self) -> bool:
        return len(self.classes) >= self.p.Q

    def observe(self, x: np.ndarray, r: float) -> int:
        """Feed one sample (unit descriptor `x`, joint-visibility ratio `r`). Returns its
        pseudo-label (a class id, or UNKNOWN). Labels of earlier samples may change later when the
        Unknown Data Manager recovers them — read `self.assignments` at the end."""
        x = np.asarray(x, dtype=float)
        sid = self.n_seen
        self.n_seen += 1
        self.assignments.append(UNKNOWN)
        if not self.in_general_regime:
            self._observe_init(x, r, sid)
        else:
            self._observe_general(x, r, sid)
        return self.assignments[sid]

    def centroids(self) -> np.ndarray:
        N = len(self.classes)
        renorm = self.p.renormalize
        if self._C_n and self.classes[0]._cent_renorm != renorm:
            self._dirty.update(range(self._C_n))
        if N > self._C_n:
            if self._C is None or self._C.shape[0] < N:
                cap = max(64, 2 * N)
                C = np.empty((cap, self.classes[0].X().shape[1]))
                if self._C is not None:
                    C[: self._C_n] = self._C[: self._C_n]
                self._C = C
            for i in range(self._C_n, N):
                c = self.classes[i]
                c._owner, c._slot = self, i
                self._C[i] = c.centroid(renorm)
            self._C_n = N
        if self._dirty:
            for i in self._dirty:
                self._C[i] = self.classes[i].centroid(renorm)
            self._dirty.clear()
        return self._C[:N]

    # ------------------------------------------------------------- §3.3.1 init
    def _observe_init(self, x, r, sid):
        pools = list(self.candidates) + (
            list(self.classes) if self.p.init_compares_promoted else []
        )
        best_sim, best = -np.inf, None
        for c in pools:
            s = float((c.X() @ x).max())
            if s > best_sim:
                best_sim, best = s, c
        if best is not None and best_sim > self.p.epsilon:
            if best in self.candidates:
                self._append(best, x, r, sid)
                best.init_sample_ids.append(sid)
                if best.n >= self.p.l:
                    self.candidates.remove(best)
                    self.classes.append(best)
                    for s_ in best.sample_ids:
                        self.assignments[s_] = best.cid
            else:
                self.assignments[sid] = best.cid
                self._insert_with_budget(best, x, r, sid)
        else:
            c = self._new_class_obj()
            c.born = "init"
            self._append(c, x, r, sid)
            c.init_sample_ids.append(sid)
            self.candidates.append(c)
        if self.in_general_regime and self.candidates:
            # unstated: leftover candidate-classes when Q is reached; default = their samples become
            # unknowns
            for c in self.candidates:
                for x_, r_, s_ in zip(c.X(), c.r, c.sample_ids, strict=False):
                    self._to_pool(x_.copy(), float(r_), s_)
            self.candidates = []

    # ------------------------------------------------------- §3.3.2 general
    def _observe_general(self, x, r, sid):
        cents = self.centroids()
        probs = class_probabilities(x, cents, self.p.upsilon)
        ok, i_star = accept(probs, self.p.tau)
        if ok:
            if self.p.stats:
                self.stats["accepted"] += 1
            c = self.classes[i_star]
            self.assignments[sid] = c.cid
            self._insert_with_budget(c, x, r, sid)
        else:
            if self.p.stats:
                self.stats["quarantined"] += 1
            self._to_pool(x, r, sid)
            if self._pool_arrivals % self.p.cluster_period == 0:
                self._cluster_unknowns()

    # --------------------------------------------------------------- storage
    def _new_class_obj(self) -> GalleryClass:
        c = GalleryClass(cid=self._next_cid)
        self._next_cid += 1
        return c

    @staticmethod
    def _append(c: GalleryClass, x, r, sid):
        c.append(np.asarray(x, dtype=float), r, sid)

    def _insert_with_budget(self, c: GalleryClass, x, r, sid, apply_eq7: bool = True):
        """Eq. 7 gate, then Eq. 10 while |C_i| > m (memory_rule == 'ours'); Fig. 6 baselines
        otherwise.
        """
        if self.p.memory_rule == "uniform":
            self._uniform_count[c.cid] = self._uniform_count.get(c.cid, 0) + 1
            if self._uniform_count[c.cid] % self.p.uniform_U != 0:
                return
        elif self.p.memory_rule == "ours":
            if apply_eq7 and sample_diversity(x, c.X()) < c.diversity():
                return
        self._append(c, x, r, sid)
        self._enforce_budget(c)

    def _enforce_budget(self, c: GalleryClass):
        while c.n > self.p.m:
            if self.p.memory_rule == "uniform":
                j = 0  # drop the oldest stored sample
            elif self.p.memory_rule == "random":
                j = int(self._memory_rng.integers(c.n))
            else:
                j = self._drop_index(c)
            c.delete(j)

    def _drop_index(self, c: GalleryClass) -> int:
        """Eq. 10 over the samples of `c` — Eq. 8 for every stored sample in one product."""
        X = c.X()
        N = len(self.classes)
        cents = self.centroids()
        logits = X @ cents.T / self.p.upsilon
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        p = e / e.sum(axis=1, keepdims=True)
        pl = np.zeros_like(p)
        pos = p > 0
        pl[pos] = p[pos] * np.log(p[pos])
        H = -pl.sum(axis=1)
        if N > 1:
            Hn = H / np.log(1.0 / N) if self.p.entropy_sign_literal else H / np.log(N)
        else:
            Hn = np.zeros_like(H)
        n = c.n
        if n > 1:
            S = c._S[:n, :n].copy()
            np.fill_diagonal(S, -np.inf)
            D = 1.0 - S.max(axis=1)
        else:
            D = np.full(n, np.inf)
        scores = self.p.gamma * Hn - (1 - self.p.gamma) * D
        return int(scores.argmax())

    # ---------------------------------------------------------- §3.4 unknowns
    def _to_pool(self, x, r, sid):
        self.assignments[sid] = UNKNOWN
        if r < self.p.quality_min_r:
            if self.p.stats:
                self.stats["filtered_r"] += 1
            return
        self.pool_x.append(np.asarray(x, dtype=float))
        self.pool_r.append(float(r))
        self.pool_ids.append(sid)
        self._pool_arrivals += 1
        if len(self.pool_x) > self.p.unknown_pool_max:
            if self.p.stats:
                self.stats["pool_discarded"] += 1
            del self.pool_x[0], self.pool_r[0], self.pool_ids[0]

    def _cluster_unknowns(self):
        if len(self.pool_x) < self.p.dbscan_min_samples or not self.classes:
            return
        P = np.stack(self.pool_x)
        labels = DBSCAN(
            eps=self.p.dbscan_eps, min_samples=self.p.dbscan_min_samples, metric="cosine"
        ).fit_predict(P)
        consumed = np.zeros(len(P), dtype=bool)
        for lab in np.unique(labels):
            if lab < 0:
                continue
            idx = np.flatnonzero(labels == lab)
            if len(idx) < self.p.l:
                continue
            if self.p.stats:
                self.stats["clustered"] += int(len(idx))
            self._integrate_cluster(
                P[idx],
                [self.pool_r[i] for i in idx],
                [self.pool_ids[i] for i in idx],
            )
            consumed[idx] = True
        keep = np.flatnonzero(~consumed)
        self.pool_x = [self.pool_x[i] for i in keep]
        self.pool_r = [self.pool_r[i] for i in keep]
        self.pool_ids = [self.pool_ids[i] for i in keep]

    def nearest_classes(self, Xw: np.ndarray) -> list[int]:
        """§3.4 approximation: the k most frequent classes among the k-nearest centroids of each x
        ∈ C_w.
        """
        cents = self.centroids()
        k = min(self.p.k, len(self.classes))
        sims = Xw @ cents.T
        nearest = np.argsort(-sims, axis=1)[:, :k]
        counts = np.bincount(nearest.ravel(), minlength=len(self.classes))
        return [int(i) for i in np.argsort(-counts, kind="stable")[:k]]

    def min_distance(self, Xw: np.ndarray, class_idx: list[int]) -> tuple[float, int]:
        """Eq. 4 restricted to `class_idx`; returns (D, index of the class holding the closest
        sample).

        Default = the printed reading (min over sample pairs, cosine distance). The alternatives are
        audit readings and are not the paper's method."""
        best, best_i = np.inf, class_idx[0]
        if self.p.merge_compare == "centroid":
            w = Xw.mean(axis=0)
            w = w / (np.linalg.norm(w) + 1e-12)
            cents = self.centroids()
            for i in class_idx:
                c = cents[i] / (np.linalg.norm(cents[i]) + 1e-12)
                d = float(1.0 - w @ c)
                if self.p.merge_distance == "euclid_unit":
                    d = float(np.sqrt(max(2.0 * d, 0.0)))
                if d < best:
                    best, best_i = d, i
            return best, best_i
        for i in class_idx:
            d = float((1.0 - Xw @ self.classes[i].X().T).min())
            if self.p.merge_distance == "euclid_unit":
                d = float(np.sqrt(max(2.0 * d, 0.0)))
            if d < best:
                best, best_i = d, i
        return best, best_i

    def _merge_readings(self, Xw: np.ndarray, class_idx: list[int]) -> dict:
        """All three readings at once, for the merge-opportunity log."""
        out = {}
        w = Xw.mean(axis=0)
        w = w / (np.linalg.norm(w) + 1e-12)
        cents = self.centroids()
        best_pair, best_cent, i_pair, i_cent = np.inf, np.inf, class_idx[0], class_idx[0]
        for i in class_idx:
            d = float((1.0 - Xw @ self.classes[i].X().T).min())
            if d < best_pair:
                best_pair, i_pair = d, i
            c = cents[i] / (np.linalg.norm(cents[i]) + 1e-12)
            dc = float(1.0 - w @ c)
            if dc < best_cent:
                best_cent, i_cent = dc, i
        out["d_min_pair_cos"] = best_pair
        out["d_min_pair_euclid_unit"] = float(np.sqrt(max(2.0 * best_pair, 0.0)))
        out["d_centroid_cos"] = best_cent
        out["nearest_pair_cid"] = self.classes[i_pair].cid
        out["nearest_cent_cid"] = self.classes[i_cent].cid
        return out

    def _integrate_cluster(self, Xw, rw, ids):
        cand = self.nearest_classes(Xw)
        D, i_near = self.min_distance(Xw, cand)
        if self.p.merge_log:
            row = self._merge_readings(Xw, cand)
            row.update(
                cluster_size=int(len(ids)),
                cluster_sids=[int(x) for x in ids],
                D=float(D),
                decision="merge" if D <= self.p.alpha else "new",
                nearest_cid=self.classes[i_near].cid,
                cand_stored={
                    self.classes[i].cid: [int(x) for x in self.classes[i].sample_ids] for i in cand
                },
            )
            self.merge_log_rows.append(row)
        if self.p.stats:
            self.stats["spawned" if D > self.p.alpha else "merged"] += 1
        if D > self.p.alpha:
            c = self._new_class_obj()
            c.born = "udm"
            c.init_sample_ids = list(ids)
            self.classes.append(c)
            for x, r, s in zip(Xw, rw, ids, strict=False):
                self._append(c, x, r, s)
        else:
            c = self.classes[i_near]
            for x, r, s in zip(Xw, rw, ids, strict=False):
                if self.p.diversity_filter_on_merge:
                    self._insert_with_budget(c, x, r, s)
                    continue
                self._append(c, x, r, s)
        for s in ids:
            self.assignments[s] = c.cid
        self._enforce_budget(c)
