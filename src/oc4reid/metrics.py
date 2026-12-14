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
"""The scores of the paper (Section 5, "Properties of the measure"), from the labels each
observation received on arrival and the person it shows. No mapping between identities and people
is chosen:

- pairwise precision, recall and F1 over all pairs of observations: a pair counts as predicted
  together if both got the same identity, as truly together if both show the same person;
- B^3 precision, recall and F1: per observation, the share of its identity that shows its person
  (precision) and the share of its person that got its identity (recall), averaged.

`score` leaves out the benchmark's junk observations and counts an unassigned observation (-1) as
an identity of its own.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def contingency(pred: np.ndarray, gt: np.ndarray) -> sparse.csr_matrix:
    """Counts per (identity, person); both given as codes 0..n-1."""
    n_p, n_g = pred.max() + 1, gt.max() + 1
    data = np.ones(len(pred), dtype=np.int64)
    return sparse.coo_matrix((data, (pred, gt)), shape=(n_p, n_g)).tocsr()


def pairwise_prf(C: sparse.csr_matrix) -> dict:
    n_ij = C.data.astype(np.float64)
    tp = float((n_ij * (n_ij - 1) / 2).sum())
    row = np.asarray(C.sum(1)).ravel().astype(np.float64)
    col = np.asarray(C.sum(0)).ravel().astype(np.float64)
    same_pred = float((row * (row - 1) / 2).sum())  # pairs predicted together
    same_gt = float((col * (col - 1) / 2).sum())  # pairs truly together
    p = tp / same_pred if same_pred else 0.0
    r = tp / same_gt if same_gt else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"pair_precision": 100 * p, "pair_recall": 100 * r, "pair_f1": 100 * f}


def bcubed(C: sparse.csr_matrix) -> dict:
    n_ij = C.data.astype(np.float64)
    rows, cols = C.nonzero()
    row = np.asarray(C.sum(1)).ravel().astype(np.float64)[rows]
    col = np.asarray(C.sum(0)).ravel().astype(np.float64)[cols]
    n = float(n_ij.sum())
    p = float((n_ij * n_ij / row).sum()) / n
    r = float((n_ij * n_ij / col).sum()) / n
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"bcubed_precision": 100 * p, "bcubed_recall": 100 * r, "bcubed_f1": 100 * f}


def score(labels: np.ndarray, gt: np.ndarray, junk=()) -> dict:
    """Pairwise and B^3 scores of `labels` (identity per observation, -1: unassigned) against
    `gt` (person per observation), junk people left out."""
    keep = ~np.isin(gt, list(junk))
    lab, g = np.asarray(labels)[keep].astype(np.int64), np.asarray(gt)[keep]
    if len(lab) == 0:
        return {"pair_precision": 0.0, "pair_recall": 0.0, "pair_f1": 0.0, "bcubed_f1": 0.0}
    unk = lab < 0
    lab[unk] = lab.max(initial=0) + 1 + np.arange(int(unk.sum()))
    C = contingency(np.unique(lab, return_inverse=True)[1], np.unique(g, return_inverse=True)[1])
    return {**pairwise_prf(C), "bcubed_f1": bcubed(C)["bcubed_f1"]}
