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
"""Appearance descriptors: OsNet x1.0 as used by the paper (§4.1: "an OsNet model trained with the
MSMT17 benchmark", applied cross-domain). Inference only; the backbone is never retrained.

The checkpoint path is a parameter.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# torchreid model zoo, "MSMT17 (combineall=True) -> Market1501 & DukeMTMC-reID", osnet_x1_0 softmax
MSMT17_WEIGHTS_SHA256 = "48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727"
MSMT17_WEIGHTS_DRIVE_ID = "1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class OsNetExtractor:
    """512-d L2-normalised OsNet descriptors for 256x128 person crops, MSMT17 weights."""

    def __init__(self, weights: Path, device: str | None = None, batch_size: int = 32):
        import torch
        from torchreid.reid.models import build_model
        from torchreid.reid.utils import load_pretrained_weights

        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(f"{weights} missing — see README (oc4reid fetch weights)")
        if sha256_of(weights) != MSMT17_WEIGHTS_SHA256:
            raise ValueError(f"{weights}: sha256 differs from the pinned MSMT17 checkpoint")
        self._torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.model = build_model("osnet_x1_0", num_classes=1000, pretrained=False)
        load_pretrained_weights(self.model, str(weights))
        self.model.eval().to(self.device)
        self._mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).to(self.device)
        self._std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1).to(self.device)

    def extract_arrays(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """images: HxWx3 float arrays in [0,1], already 256x128. Returns (N, 512) unit vectors."""
        torch = self._torch
        out = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch_size):
                batch = np.stack(images[i : i + self.batch_size])
                x = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device)
                x = (x - self._mean) / self._std
                f = self.model(x)
                out.append(torch.nn.functional.normalize(f, dim=1).cpu())
        return torch.cat(out).numpy()
