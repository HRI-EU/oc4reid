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
"""Per-frame feature extraction for a dataset split, one shard per tracklet, crash-resumable.

One configuration: MSMT17 OsNet descriptors and keypoint-RCNN poses at detector input size
`min_size`. A shard
`<features_dir>/<person>_<tracklet>.npz` (tracklets as `data.datasets` forms them) holds per
frame: `osnet` (N, 512) float16 L2-normalised descriptors; `kp_xy` (N, 17, 2); `kp_score`
(N, 17); `det_score` (N) — 0 where no person was found (kp_* zero there); `frame_names` (N,);
plus `pose_min_size`, `pose_model`,
`osnet_weights`, `osnet_sha256`. Existing shards are skipped; a shard is written to a temporary
name and renamed, so an interrupted run never leaves a partial one under its final name. Once
every tracklet of a split has its shard, `_complete.json` records the count (`features_complete`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from oc4reid.features.osnet import MSMT17_WEIGHTS_SHA256, OsNetExtractor

COMPLETE = "_complete.json"


def features_complete(features_dir: Path) -> bool:
    """Every tracklet of the split has its shard (the marker written by a finished extraction)."""
    marker = Path(features_dir) / COMPLETE
    if not marker.exists():
        return False
    n = json.loads(marker.read_text())["tracklets"]
    return (
        len(list(Path(features_dir).glob("*.npz")))
        - len(list(Path(features_dir).glob("*.tmp.npz")))
        >= n
    )


def _pose_keypointrcnn(min_size: int, device):
    import torch
    import torchvision

    model = torchvision.models.detection.keypointrcnn_resnet50_fpn(
        weights=torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT,
        min_size=min_size,
        max_size=min_size,
    )
    model = model.eval().to(device)

    def run(imgs):
        n = len(imgs)
        kp_xy = np.zeros((n, 17, 2), np.float32)
        kp_score = np.zeros((n, 17), np.float32)
        det = np.zeros(n, np.float32)
        with torch.no_grad():
            for j, im in enumerate(imgs):
                o = model([torchvision.transforms.functional.to_tensor(im).to(device)])[0]
                if len(o["scores"]):
                    det[j] = float(o["scores"][0])
                    kp_xy[j] = o["keypoints"][0, :, :2].cpu().numpy()
                    kp_score[j] = o["keypoints_scores"][0].cpu().numpy()
        return kp_xy, kp_score, det

    return run


def extract_tracklets(
    tracklets: dict[str, list[Path]],
    features_dir: Path,
    weights: Path,
    *,
    min_size: int = 256,
    batch_size: int = 32,
    max_tracklets: int | None = None,
    progress=None,
) -> dict:
    """Write the missing shards of `tracklets` (a split, `Dataset.tracklets`) to `features_dir`.

    `max_tracklets`: only the first N tracklets in key order — the ones a run with the same
    `--max-tracklets` is fed. When the whole split is done, writes the completion marker.
    Returns counts."""
    import torch
    from PIL import Image

    features_dir = Path(features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)
    whole = dict(tracklets)
    trs = dict(list(whole.items())[:max_tracklets]) if max_tracklets else whole
    todo = {k: v for k, v in trs.items() if not (features_dir / f"{k}.npz").exists()}
    n_todo = sum(len(v) for v in todo.values())
    if not todo:
        _mark_complete(features_dir, whole)
        return {"tracklets": len(trs), "extracted": 0, "frames": 0}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    osnet = OsNetExtractor(weights, device=str(device), batch_size=batch_size)
    pose = _pose_keypointrcnn(min_size, device)
    done = 0
    for key, paths in todo.items():
        imgs = [Image.open(p).convert("RGB") for p in paths]
        arrs = [
            np.asarray(im.resize((128, 256), Image.BILINEAR), dtype=np.float32) / 255.0
            for im in imgs
        ]
        feats = osnet.extract_arrays(arrs).astype(np.float16)
        kp_xy, kp_score, det = pose(imgs)
        tmp = features_dir / f"{key}.npz.tmp.npz"
        np.savez(
            tmp,
            osnet=feats,
            kp_xy=kp_xy,
            kp_score=kp_score,
            det_score=det,
            frame_names=np.array([p.name for p in paths]),
            pose_min_size=np.int32(min_size),
            pose_model=np.str_("keypointrcnn"),
            osnet_weights=np.str_("msmt17"),
            osnet_sha256=np.str_(MSMT17_WEIGHTS_SHA256),
        )
        os.replace(tmp, features_dir / f"{key}.npz")
        done += len(paths)
        if progress is not None:
            progress(done, n_todo, key)
    _mark_complete(features_dir, whole)
    return {"tracklets": len(trs), "extracted": len(todo), "frames": n_todo, "device": str(device)}


def _mark_complete(features_dir: Path, whole: dict) -> None:
    """Write the completion marker when every tracklet of the split has its shard."""
    if all((features_dir / f"{k}.npz").exists() for k in whole):
        (features_dir / COMPLETE).write_text(json.dumps({"tracklets": len(whole)}))
