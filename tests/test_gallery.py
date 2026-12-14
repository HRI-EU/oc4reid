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
"""Hand-computed checks of Eq. 4-10 and a synthetic end-to-end stream."""

import math

import numpy as np

from oc4reid.methods.self_adaptive.gallery import (
    UNKNOWN,
    GalleryClass,
    Params,
    SelfAdaptiveGallery,
    class_diversity,
    entropy,
    sample_diversity,
)

E1, E2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def test_eq5_sample_diversity():
    # min over (0,1) and (0.6,0.8) of 1 - x.x_j with x=(1,0): min(1 - 0, 1 - 0.6) = 0.4
    assert math.isclose(sample_diversity(E1, np.array([E2, [0.6, 0.8]])), 0.4)
    assert sample_diversity(E1, np.empty((0, 2))) == float("inf")


def test_eq6_class_diversity():
    # {(1,0),(0,1)}: one pair, 1 - 0 = 1
    assert math.isclose(class_diversity(np.array([E1, E2])), 1.0)
    # add a duplicate (1,0): the closest pair has distance 0
    assert math.isclose(class_diversity(np.array([E1, E2, E1])), 0.0)
    assert class_diversity(np.array([E1])) == 0.0


def test_eq8_entropy():
    # uniform over 4 classes: ln 4 ; a one-hot: 0
    assert math.isclose(entropy(np.full(4, 0.25)), math.log(4))
    assert entropy(np.array([1.0, 0.0])) == 0.0


def test_eq7_gate_blocks_a_redundant_sample():
    g = SelfAdaptiveGallery(Params(m=10))
    c = GalleryClass(cid=0)
    for x in (E1, E2):
        g._append(c, x, 1.0, len(c.x))
    g.classes.append(c)
    # D(C) = 1 ; a second (1,0) has D_i = 0 < 1 -> not stored
    g._insert_with_budget(c, E1, 1.0, 2)
    assert len(c.x) == 2
    # (-1,0): D_i = min(1-(-1), 1-0) = 1 >= 1 -> stored
    g._insert_with_budget(c, -E1, 1.0, 3)
    assert len(c.x) == 3


def test_eq10_drops_the_redundant_low_diversity_sample():
    # N = 2 classes. class 0 = {(1,0), (0,1), (1,0)} exceeds m = 2; class 1 = {(0,1)}.
    # Literal centroid of class 0 = (2/3, 1/3); class 1 centroid = (0,1); v = 0.1.
    # x=(1,0): logits (6.667, 0)   ; x=(0,1): logits (3.333, 10.0) -> the SAME logit gap 6.667,
    # so all three samples have the same entropy H, Hn = H / ln 2.
    # Diversity: both (1,0) copies have D_i = 0, (0,1) has D_i = 1.
    # score = 0.6*Hn - 0.4*D_i  -> maximal for a (1,0) copy; argmax returns the first, index 0.
    g = SelfAdaptiveGallery(Params(m=2))
    c0, c1 = GalleryClass(cid=0), GalleryClass(cid=1)
    for x in (E1, E2, E1):
        g._append(c0, x, 1.0, len(c0.x))
    g._append(c1, E2, 1.0, 10)
    g.classes += [c0, c1]
    assert g._drop_index(c0) == 0
    g._enforce_budget(c0)
    np.testing.assert_allclose(c0.X(), [E2, E1])
    assert c0.sample_ids == [1, 2]


def test_eq10_literal_sign_would_drop_the_diverse_sample():
    # same setup with the equation as printed (divide by log(1/N) < 0): score = -0.6*Hn - 0.4*D_i,
    # still maximal at D_i = 0 -> index 0.  With gamma = 0 both variants agree: argmax(-D_i) = 0.
    g = SelfAdaptiveGallery(Params(m=2, entropy_sign_literal=True))
    c0, c1 = GalleryClass(cid=0), GalleryClass(cid=1)
    for x in (E1, E2, E1):
        g._append(c0, x, 1.0, len(c0.x))
    g._append(c1, E2, 1.0, 10)
    g.classes += [c0, c1]
    assert g._drop_index(c0) == 0


def test_eq4_new_class_vs_merge():
    # class 0 = {(1,0)}, class 1 = {(0,1)}, k = 1. Cluster {(0.8,0.6), (0.6,0.8)}:
    # nearest centroid of (0.8,0.6) is class 0, of (0.6,0.8) class 1 -> counts 1,1 -> stable top-1 =
    # class 0.
    # D = min(1-0.8, 1-0.6) = 0.2 restricted to class 0.
    def make(alpha):
        g = SelfAdaptiveGallery(Params(k=1, alpha=alpha, l=2, m=10, Q=1))
        for cid, x in ((0, E1), (1, E2)):
            c = GalleryClass(cid=cid)
            g._append(c, x, 1.0, cid)
            g.classes.append(c)
        g._next_cid = 2
        g.assignments = [0, 1, UNKNOWN, UNKNOWN]
        return g

    Xw = np.array([[0.8, 0.6], [0.6, 0.8]])
    g = make(alpha=0.1)
    assert g.nearest_classes(Xw) == [0]
    assert math.isclose(g.min_distance(Xw, [0])[0], 0.2)
    g._integrate_cluster(Xw, [1.0, 1.0], [2, 3])
    assert len(g.classes) == 3 and g.assignments[2:] == [2, 2]  # 0.2 > 0.1 -> new class
    g = make(alpha=0.25)
    g._integrate_cluster(Xw, [1.0, 1.0], [2, 3])
    assert len(g.classes) == 2 and g.assignments[2:] == [0, 0]  # 0.2 <= 0.25 -> merged into class 0
    assert len(g.classes[0].x) == 3


def synthetic_stream(seed=0, n_ids=5, d=8, tracklets=10, frames=20, sigma=0.08):
    rng = np.random.default_rng(seed)
    while True:
        means = rng.normal(size=(n_ids, d))
        means /= np.linalg.norm(means, axis=1, keepdims=True)
        S = means @ means.T
        np.fill_diagonal(S, 0)
        if S.max() <= 0.3:
            break
    items = []
    for i in range(n_ids):
        for _t in range(tracklets):
            X = means[i] + rng.normal(scale=sigma, size=(frames, d))
            X /= np.linalg.norm(X, axis=1, keepdims=True)
            items.append((i, X))
    rng.shuffle(items)
    X = np.concatenate([x for _, x in items])
    gt = np.concatenate([[i] * frames for i, _ in items])
    return X, gt


def run_stream(X, **params):
    g = SelfAdaptiveGallery(Params(**params))
    for x in X:
        g.observe(x, 1.0)
    return g
