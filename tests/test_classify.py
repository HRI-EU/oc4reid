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
"""Hand-computed checks of Eq. 1-3 (Casao et al. 2023). Every expected value below is derived in the
comment next to it, never by calling the module."""

import math

import numpy as np

from oc4reid.methods.self_adaptive.classify import (
    accept,
    class_probabilities,
    visibility_ratio,
    weighted_centroid,
)

S_T = 4  # toy skeleton with 4 joints


def test_visibility_ratio():
    # r = s / s_T : 4/4 = 1, 2/4 = 0.5, 1/4 = 0.25
    np.testing.assert_allclose(visibility_ratio([4, 2, 1], S_T), [1.0, 0.5, 0.25])


def test_weighted_centroid_is_the_literal_weighted_mean():
    # class A: (1,0) weight 1, (0,1) weight 0.5
    # x̄ = (1*(1,0) + 0.5*(0,1)) / 1.5 = (1/1.5, 0.5/1.5) = (2/3, 1/3)
    c = weighted_centroid([[1, 0], [0, 1]], [1.0, 0.5])
    np.testing.assert_allclose(c, [2 / 3, 1 / 3])
    # a weighted mean of unit vectors is NOT unit-norm: |x̄| = sqrt(4/9 + 1/9) = sqrt(5)/3
    assert math.isclose(np.linalg.norm(c), math.sqrt(5) / 3)
    # class C: (-1,0) weight 0.75, (0,-1) weight 0.25 → (-0.75, -0.25) / 1.0
    np.testing.assert_allclose(weighted_centroid([[-1, 0], [0, -1]], [0.75, 0.25]), [-0.75, -0.25])


def test_weighted_centroid_renormalized_variant():
    # (2/3, 1/3) / (sqrt(5)/3) = (2, 1) / sqrt(5) = (0.894427..., 0.447213...)
    c = weighted_centroid([[1, 0], [0, 1]], [1.0, 0.5], renormalize=True)
    np.testing.assert_allclose(c, [2 / math.sqrt(5), 1 / math.sqrt(5)])


def test_weighted_centroid_all_zero_weights_is_the_unweighted_mean():
    # Eq. 2 is undefined when every r is 0; the code takes its limit, the unweighted mean.
    np.testing.assert_allclose(weighted_centroid([[1, 0], [0, 1]], [0.0, 0.0]), [0.5, 0.5])


def test_softmax_two_classes_by_hand():
    # centroids (1,0), (0,1); query (1,0); υ = 1
    # logits = (1, 0) → p = (e/(e+1), 1/(e+1)) = (0.7310585786, 0.2689414214)
    e = math.e
    p = class_probabilities([1, 0], [[1, 0], [0, 1]], upsilon=1.0)
    np.testing.assert_allclose(p, [e / (e + 1), 1 / (e + 1)], rtol=1e-9)
    assert math.isclose(p.sum(), 1.0)


def test_eq3_ratio_equals_exp_of_similarity_gap_over_upsilon():
    # ratio p_1/p_2 = exp((sim_1 - sim_2)/υ) = exp(1/1) = e ≈ 2.71828
    p = class_probabilities([1, 0], [[1, 0], [0, 1]], upsilon=1.0)
    assert math.isclose(p[0] / p[1], math.e, rel_tol=1e-9)
    assert accept(p, tau=2.0) == (True, 0)  # e ≥ 2
    assert accept(p, tau=3.0) == (False, 0)  # e < 3


def test_three_classes_confident_query():
    # A=(2/3,1/3), B=(0,1), C=(-0.75,-0.25); query (1,0); υ = 0.1
    # logits = (6.666..., 0, -7.5); ratio top/runner-up = exp(6.666...) = 785.77...
    cents = np.array([[2 / 3, 1 / 3], [0, 1], [-0.75, -0.25]])
    p = class_probabilities([1, 0], cents, upsilon=0.1)
    assert p.argmax() == 0
    assert math.isclose(p[0] / p[1], math.exp(20 / 3), rel_tol=1e-9)
    assert accept(p, tau=2.0) == (True, 0)


def test_three_classes_exact_tie_is_rejected():
    # query (1/√2, 1/√2): sim_A = (2/3 + 1/3)/√2 = 1/√2, sim_B = 1/√2 → p_A = p_B exactly
    # ratio = 1 < τ = 2 → doubtful → unknown pool. Tie: argmax returns the first index (0).
    cents = np.array([[2 / 3, 1 / 3], [0, 1], [-0.75, -0.25]])
    q = np.array([1, 1]) / math.sqrt(2)
    p = class_probabilities(q, cents, upsilon=0.1)
    assert math.isclose(p[0], p[1], rel_tol=1e-12)
    ok, i_star = accept(p, tau=2.0)
    assert ok is False and i_star == 0


def test_single_class_convention():
    # Eq. 3 has no runner-up with N = 1 — the paper never reaches Eq. 3 before Q = 20 classes exist;
    # the module's convention is "confident", recorded as a choice the paper does not make.
    assert accept(np.array([1.0]), tau=2.0) == (True, 0)
