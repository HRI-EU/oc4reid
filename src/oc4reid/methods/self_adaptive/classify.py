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
"""Eq. 1-3 of Casao et al. 2023 (Sensors 23:2662), transcribed from the JATS full text.

Eq. 2   x̄_i = Σ_j r_ij x_ij / Σ_j r_ij ,   r_ij = s_ij / s_T
Eq. 1   p_i(x_q) = exp(x̄_iᵀ x_q / υ) / Σ_j exp(x̄_jᵀ x_q / υ)
Eq. 3   max_i p_i(x_q) / max_{j≠i} p_j(x_q) ≥ τ

`x_q` and `x_ij` are the L2-normalised appearance descriptors. The paper does not say whether
x̄_i is re-normalised after the weighted mean (a mean of unit vectors is not unit-norm); the
default here follows the equation literally (no re-normalisation) and `renormalize` exposes the
alternative as a sweep dimension.
"""

from __future__ import annotations

import numpy as np


def visibility_ratio(joints_detected: np.ndarray, joints_total: int) -> np.ndarray:
    """r_ij = s_ij / s_T (Eq. 2's weight)."""
    return np.asarray(joints_detected, dtype=float) / float(joints_total)


def weighted_centroid(x: np.ndarray, r: np.ndarray, renormalize: bool = False) -> np.ndarray:
    """Eq. 2. `x` is (m, d) of unit descriptors, `r` is (m,) visibility ratios."""
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    total = r.sum()
    if total <= 0:
        # Eq. 2 is undefined when every r_ij is 0 (a class whose stored samples all lack a
        # detected joint — 0.6 % of MARS samples, never seen on Duke). The paper does not
        # define this case; we take Eq. 2's limit, the unweighted mean.
        c = x.mean(axis=0)
    else:
        c = (r[:, None] * x).sum(axis=0) / total
    if renormalize:
        c = c / np.linalg.norm(c)
    return c


def class_probabilities(x_q: np.ndarray, centroids: np.ndarray, upsilon: float) -> np.ndarray:
    """Eq. 1. `centroids` is (N, d); returns p_i(x_q) for i = 1..N."""
    logits = np.asarray(centroids, dtype=float) @ np.asarray(x_q, dtype=float) / upsilon
    logits = logits - logits.max()
    e = np.exp(logits)
    return e / e.sum()


def accept(probs: np.ndarray, tau: float) -> tuple[bool, int]:
    """Eq. 3. Returns (confident, i*) with i* = argmax_i p_i.

    With a single class max_{j≠i} p_j does not exist; the paper never reaches Eq. 3 with N < Q
    (Q = 20), so N == 1 is treated as confident by convention and flagged in the tests.
    """
    probs = np.asarray(probs, dtype=float)
    i_star = int(probs.argmax())
    if probs.size == 1:
        return True, i_star
    runner_up = np.max(np.delete(probs, i_star))
    return bool(probs[i_star] / runner_up >= tau), i_star
