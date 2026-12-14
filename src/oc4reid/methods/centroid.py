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
"""The centroid baselines: the closest prior art of our method, re-implemented on our protocol.

Both assign every observation on arrival to the identity whose centroid is most similar (cosine on
the fixed descriptor) if the similarity reaches `tau_assign`, else found a new identity whose
centroid is the observation itself. They differ in the centroid:

- `mean` -- after COFC (Kulshreshtha and Guha, ICIP 2018): the running mean of all members of the
  identity. COFC assigns whole face tracks and adds temporal constraints; here, as for every
  method compared, each observation is assigned on its own.
- `buffer` -- after MICRO-TRACK (Cunico and Cristani, ECCV-W 2024): the mean of the identity's last
  `buffer_k` members (a circular buffer). MICRO-TRACK compares by Euclidean distance and may
  withhold re-identification below a confidence score; here cosine, and every observation gets an
  answer (the requirement of the task). The paper leaves `buffer_k` open: it is tuned.
- `ema` -- after JDE (Wang et al., ECCV 2020) and StrongSORT (Du et al., TMM 2023): an exponential
  moving average template, `e <- ema_alpha * e + (1 - ema_alpha) * x` on the normalised template
  (normalised again after each update, as StrongSORT); their alpha is 0.9, here it is tuned.

Neither splits or merges identities. The stored vectors -- one synthetic centroid per identity
(`mean`), up to `buffer_k` observations per identity (`buffer`) -- are what `stored_pct` counts.
"""

from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits

MODES = ("mean", "buffer", "ema")

#: The baselines as methods of the comparison: config section -> its description in tables.
BASELINES = {
    "centroid_mean": "centroid baseline after COFC: nearest running mean of an identity",
    "centroid_buffer": "centroid baseline after MICRO-TRACK: nearest centroid of an identity's "
    "last K members",
    "centroid_ema": "EMA template baseline after JDE / StrongSORT: nearest exponential moving "
    "average of an identity",
}


def stream(X: np.ndarray, settings: dict, progress=None) -> tuple[np.ndarray, int]:
    """Assign every observation of `X` by a centroid baseline (`settings['mode']`).

    `X`: the stream, one unit descriptor per row (float32), in the order observed. Returns each
    observation's identity on arrival and the number of stored vectors at the end."""
    mode = settings["mode"]
    if mode not in MODES:
        raise ValueError(f"centroid mode {mode!r}; expected one of {MODES}")
    alpha = float(settings["ema_alpha"]) if mode == "ema" else 0.0
    tau = float(settings["tau_assign"])
    k_buf = int(settings["buffer_k"]) if mode == "buffer" else 0
    euclid = (settings.get("distance") or "cosine") == "euclidean"
    if euclid and mode not in ("mean", "buffer"):
        raise ValueError(f"distance euclidean applies to the mean and buffer modes, not {mode!r}")
    n, d = X.shape

    cap = 1024
    dtype = np.float64 if euclid else np.float32  # euclidean: COFC's float64 arithmetic
    sums = np.zeros((cap, d), dtype)  # sum of the members in the centroid
    cen = np.zeros((cap, d), dtype)  # euclidean: the mean itself and its squared length
    csq = np.zeros(cap, dtype)
    unit = np.zeros((cap, d), np.float32)  # the centroid, normalised (for the cosine)
    counts = np.zeros(cap, np.int64)  # members in the centroid (capped at buffer_k)
    buffers: list[list[np.ndarray]] = []  # buffer mode: the last members, circular, grown as
    # they arrive (not reserved: at a high tau most identities keep one member)
    heads: list[int] = []
    ident = np.empty(n, dtype=np.int64)
    m = 0  # identities so far

    with threadpool_limits(limits=1):  # single-threaded, like every method compared
        for i in range(n):
            x = X[i]
            j = -1
            if m and euclid:
                d2 = 1.0 + csq[:m] - 2.0 * (cen[:m] @ x.astype(np.float64))
                j = int(np.argmin(d2))
                if d2[j] > 2.0 - 2.0 * tau:
                    j = -1
            elif m:
                sims = unit[:m] @ x
                j = int(np.argmax(sims))
                if sims[j] < tau:
                    j = -1
            if j < 0:  # a new identity, its centroid the observation itself
                if m == cap:
                    cap *= 2
                    sums, unit, cen = (np.resize(a, (cap, d)) for a in (sums, unit, cen))
                    counts, csq = np.resize(counts, cap), np.resize(csq, cap)
                j, m = m, m + 1
                sums[j], counts[j] = x, 1
                if mode == "buffer":
                    buffers.append([x])
                    heads.append(1)
            elif mode == "mean":
                sums[j] += x
                counts[j] += 1
            elif mode == "ema":  # the normalised template moves towards the observation
                sums[j] = alpha * unit[j] + (1.0 - alpha) * x
                counts[j] += 1
            else:  # buffer: the oldest member leaves once the buffer is full
                h = heads[j] % k_buf
                if counts[j] == k_buf:
                    sums[j] -= buffers[j][h]
                    buffers[j][h] = x
                else:
                    counts[j] += 1
                    buffers[j].append(x)
                sums[j] += x
                heads[j] += 1
            c = sums[j]
            unit[j] = c / max(float(np.linalg.norm(c)), 1e-12)
            if euclid:
                cen[j] = c / counts[j]
                csq[j] = cen[j] @ cen[j]
            ident[i] = j
            if progress is not None and ((i + 1) % 500 == 0 or i + 1 == n):
                progress(i + 1, n, f"{m} identities")
    return ident, int(m) if mode in ("mean", "ema") else int(counts[:m].sum())
