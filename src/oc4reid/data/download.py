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
"""Bring the inputs into place (scripts/download.sh): the two models and the benchmarks.

Models, downloaded and pinned:
- OsNet x1.0 trained on MSMT17 (torchreid model zoo, cross-domain, combineall), by sha256;
- keypoint-RCNN ResNet-50 FPN on COCO (torchvision), by the hash in its file name.

Benchmarks, checked by their image counts per split (`datasets.<b>.images`):
- Market-1501 and MARS: "for research only, do not distribute" -- each user fetches them from the
  authors. With `download.<b>.archives` set (the archive links of the authors' project page), they
  are downloaded and unpacked; otherwise the command says where to get them and where they go.
- DukeMTMC-VideoReID: its parent data set DukeMTMC was withdrawn by its authors in 2019, so it is
  never downloaded here; the command only checks for it and says how it is laid out.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

from oc4reid.features.osnet import MSMT17_WEIGHTS_DRIVE_ID, MSMT17_WEIGHTS_SHA256, sha256_of

KEYPOINTRCNN_FILE = "keypointrcnn_resnet50_fpn_coco-fc266e95.pth"


def osnet_weights(config: dict) -> Path:
    return Path(config["paths"]["models"]) / "reid" / "osnet_x1_0_msmt17.pth"


def torch_home(config: dict) -> Path:
    return Path(config["paths"]["models"]) / "torch"


def fetch_osnet(path: Path) -> str:
    """Download the MSMT17 OsNet checkpoint (Google Drive) and verify it."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        _download(f"https://drive.google.com/uc?id={MSMT17_WEIGHTS_DRIVE_ID}", part)
        part.replace(path)
    if sha256_of(path) != MSMT17_WEIGHTS_SHA256:
        raise ValueError(f"{path}: sha256 differs from the pinned checkpoint; delete it, retry")
    return "present (sha256 verified)"


def fetch_keypointrcnn(home: Path) -> str:
    """Download the keypoint-RCNN weights where torchvision looks for them (`TORCH_HOME`)."""
    path = home / "hub" / "checkpoints" / KEYPOINTRCNN_FILE
    if path.exists():
        return "present"
    import torch
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights

    path.parent.mkdir(parents=True, exist_ok=True)
    url = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT.url
    torch.hub.download_url_to_file(url, str(path), hash_prefix="fc266e95")
    return "downloaded"


def count_images(root: Path) -> int:
    n = 0
    for _, _, files in os.walk(root):
        n += sum(f.endswith(".jpg") for f in files)
    return n


def check_benchmark(config: dict, key: str) -> dict:
    """Image counts of every split against the expected ones."""
    ds = config["datasets"][key]
    root = Path(ds["root"])
    state = {}
    for split, folder in ds["splits"].items():
        d = root / folder
        n = count_images(d) if d.is_dir() else 0
        state[split] = {"folder": str(d), "images": n, "expected": ds["images"][split]}
    return state


def _complete(state: dict) -> bool:
    return all(s["images"] == s["expected"] for s in state.values())


def drive_url(url: str) -> str | None:
    """The direct download address of a Google Drive file link, or None for another link.

    Keeps the `resourcekey` that Drive requires for older shared files (ids starting with 0B);
    gdown drops it. `confirm=t` skips the virus-scan page of large files."""
    from urllib.parse import parse_qs, urlparse

    u = urlparse(url)
    if not u.netloc.endswith(("drive.google.com", "drive.usercontent.google.com")):
        return None
    q = parse_qs(u.query)
    parts = u.path.split("/")
    file_id = parts[parts.index("d") + 1] if "d" in parts else (q.get("id") or [""])[0]
    if not file_id:
        raise ValueError(f"no file id in the Drive link {url}")
    direct = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    if q.get("resourcekey"):
        direct += f"&resourcekey={q['resourcekey'][0]}"
    return direct


def _download(url: str, dst: Path) -> None:
    """Fetch `url` into `dst`; refuse an HTML page where an archive was expected."""
    import requests

    with requests.get(drive_url(url) or url, stream=True, timeout=60) as r:
        r.raise_for_status()
        if "text/html" in r.headers.get("Content-Type", ""):
            raise RuntimeError(
                f"{url} returned a web page, not the archive (no access, or the daily download "
                "quota of the file is used up). Download it in a browser instead."
            )
        with open(dst, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def fetch_benchmark(config: dict, key: str) -> dict:
    """Check a benchmark; download and unpack its archives if they are configured and it is not
    complete. Returns its state and, if still incomplete, what to do."""
    ds = config["datasets"][key]
    state = check_benchmark(config, key)
    if _complete(state):
        return {"benchmark": key, "status": "present", "splits": state}
    dl = (config.get("download") or {}).get(key) or {}
    archives = dl.get("archives") or []
    if archives and not dl.get("check_only"):
        root = Path(ds["root"])
        unpack_to = Path(config["paths"]["benchmarks"]) / (dl.get("unpack_into") or "")
        unpack_to.mkdir(parents=True, exist_ok=True)
        for url in archives:
            part = unpack_to / f"{key}-{archives.index(url)}.zip.part"
            _download(url, part)
            if not zipfile.is_zipfile(part):
                raise RuntimeError(f"{url}: the download is not a zip archive ({part})")
            with zipfile.ZipFile(part) as z:  # extractall keeps members inside unpack_to
                z.extractall(unpack_to)
            part.unlink()
        state = check_benchmark(config, key)
        if _complete(state):
            return {"benchmark": key, "status": "downloaded", "splits": state, "root": str(root)}
    return {"benchmark": key, "status": "missing", "splits": state, "how": dl.get("how", "")}


def download(config: dict, benchmarks: list[str], models: bool = True) -> dict:
    """Models and benchmarks; what is still missing is listed with how to get it."""
    out: dict = {}
    if models:
        out["osnet"] = fetch_osnet(osnet_weights(config))
        out["keypointrcnn"] = fetch_keypointrcnn(torch_home(config))
    out["benchmarks"] = [fetch_benchmark(config, b) for b in benchmarks]
    return out
