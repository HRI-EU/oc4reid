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
"""The methods compared. Every implementation is one function

    stream(X, settings, progress=None) -> (identity per observation, stored vectors at the end)

that sees the observations one at a time, in the order given, and answers each on arrival. Which
method uses which implementation with which defaults is configuration (config/config.yaml,
`methods:`).

- `ours`             our method: one nearest-neighbour rule over a short-term window and the
                     medoids of earlier windows, with an identity split (paper, Section 3)
- `self_adaptive`    the self-adaptive gallery of Casao et al. 2023; also gets each observation's
                     keypoint visibility (`visibility=`); -1: no identity on arrival
- `centroid`         running mean, last-K mean and EMA template (one module, `mode`)
- `exemplar`         the exemplar set after DeepSORT
- `multi_prototype`  the multi-prototype memory after HMP
"""

from __future__ import annotations

from collections.abc import Callable

from oc4reid.methods import centroid, exemplar, multi_prototype, ours, self_adaptive

IMPLS: dict[str, Callable] = {
    "ours": ours.stream,
    "self_adaptive": self_adaptive.stream,
    "centroid": centroid.stream,
    "exemplar": exemplar.stream,
    "multi_prototype": multi_prototype.stream,
}

#: Implementations that work on float64 descriptors and need each observation's keypoint
#: visibility (the self-adaptive gallery weighs its samples by it, Eq. 2).
NEEDS_VISIBILITY = {"self_adaptive"}
