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
"""Hand-computed toy (10 observations): people A,A,A,A,B,B,B,C,C,C.

Identities: 0 = {A,A} (obs 0,1), 1 = {A,B} (obs 2,4), 2 = {B,C,C} (obs 5,7,8); obs 3 (A), 6 (B),
9 (C) unassigned, each an identity of its own.
"""

import numpy as np

from oc4reid.metrics import score

GT = np.array(list("AAAABBBCCC"))
LABELS = np.array([0, 0, 1, -1, 1, 2, -1, 2, 2, -1])


def test_pairwise():
    s = score(LABELS, GT)
    # pairs predicted together: C(2,2) + C(2,2) + C(3,2) = 5; of them truly together: (A,A),
    # (C,C) = 2; truly together: C(4,2) + C(3,2) + C(3,2) = 12.
    assert abs(s["pair_precision"] - 40.0) < 1e-9
    assert abs(s["pair_recall"] - 100 * 2 / 12) < 1e-9
    p, r = 0.4, 2 / 12
    assert abs(s["pair_f1"] - 100 * 2 * p * r / (p + r)) < 1e-9


def test_bcubed():
    # precision per observation: 1, 1, 1/2, 1, 1/2, 1/3, 1, 2/3, 2/3, 1;
    # recall: 2/4, 2/4, 1/4, 1/4, 1/3, 1/3, 1/3, 2/3, 2/3, 1/3
    p = (1 + 1 + 0.5 + 1 + 0.5 + 1 / 3 + 1 + 2 / 3 + 2 / 3 + 1) / 10
    r = (0.5 + 0.5 + 0.25 + 0.25 + 1 / 3 + 1 / 3 + 1 / 3 + 2 / 3 + 2 / 3 + 1 / 3) / 10
    assert abs(score(LABELS, GT)["bcubed_f1"] - 100 * 2 * p * r / (p + r)) < 1e-9


def test_perfect_and_junk_left_out():
    assert score(np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2]), GT)["pair_f1"] == 100.0
    # junk people are fed but not scored: merging them into A changes nothing
    gt = np.array(list("AAAABBBCCCJJ"))
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0])
    assert score(labels, gt, junk=["J"])["pair_f1"] == 100.0
