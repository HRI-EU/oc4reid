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
"""The benchmarks as data: where each lies, its splits, how its images form tracklets, its junk.

A dataset is an entry of `datasets:` in the configuration — `root`, `splits` (`train`,
`test` -> folder), `layout`, and `junk` (person ids fed to the methods but excluded from every
score).

Every layout yields tracklets keyed `<person>_<tracklet>`, so the person id of a shard is always
the part before the first `_` and the methods need no dataset-specific code:

- `dirs`   `<split>/<person>/<tracklet>/*.jpg` (DukeMTMC-VideoReID) -> `0002_2197`
- `flat`   `<split>/<person>_c<cam>s<seq>_<frame>_<box>.jpg` (Market-1501): images of one person,
           camera and sequence form a pseudo-tracklet, in frame order -> `0002_c1s1`
- `mars`   `<split>/<person>/<person>C<cam>T<tracklet>F<frame>.jpg` (MARS) -> `0001_C1T0001`
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

#: The extraction configuration a feature folder is named after (OsNet MSMT17, keypoint-RCNN @ 256).
FEATURE_TAG = "osnet_msmt17-keypointrcnn256"
SPLITS = ("train", "test")

_FLAT = re.compile(r"^(-?\d+)_c(\d+)s(\d+)_(\d+)_(\d+)\.jpg$")
_MARS = re.compile(r"^(\d{4}|00-1)C(\d)T(\d{4})F(\d+)\.jpg$")


@dataclass(frozen=True)
class Dataset:
    key: str
    name: str
    kind: str  # video | image
    root: Path
    splits: dict[str, str]
    layout: str
    junk: frozenset[str] = frozenset()

    def split_dir(self, split: str) -> Path:
        if split not in self.splits:
            raise ValueError(f"{self.key}: unknown split {split!r}; one of {sorted(self.splits)}")
        return self.root / self.splits[split]

    def tracklets(self, split: str) -> dict[str, list[Path]]:
        """`{shard key: frame paths in order}` of a split, keys sorted."""
        root = self.split_dir(split)
        if not root.is_dir():
            raise FileNotFoundError(f"{root} missing: run scripts/download.sh first")
        return dict(sorted(_LAYOUTS[self.layout](root).items()))


def _dirs(root: Path) -> dict[str, list[Path]]:
    out = {}
    for pid in os.scandir(root):
        if pid.is_dir():
            for tr in os.scandir(pid.path):
                if tr.is_dir():
                    out[f"{pid.name}_{tr.name}"] = sorted(Path(tr.path).glob("*.jpg"))
    return out


def _flat(root: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[tuple[int, int, Path]]] = defaultdict(list)
    for f in os.scandir(root):
        m = _FLAT.match(f.name)
        if m:  # anything else (e.g. Thumbs.db) is not an image of the benchmark
            pid, cam, seq, frame, box = m.groups()
            groups[f"{pid}_c{cam}s{seq}"].append((int(frame), int(box), Path(f.path)))
    return {k: [p for _, _, p in sorted(v)] for k, v in groups.items()}


def _mars(root: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for pid in os.scandir(root):
        if pid.is_dir():
            for f in os.scandir(pid.path):
                m = _MARS.match(f.name)
                if m:
                    p, cam, trk, frame = m.groups()
                    groups[f"{p}_C{cam}T{trk}"].append((int(frame), Path(f.path)))
    return {k: [p for _, p in sorted(v)] for k, v in groups.items()}


_LAYOUTS = {"dirs": _dirs, "flat": _flat, "mars": _mars}


def get_dataset(config: dict, key: str) -> Dataset:
    """The benchmark `key` of `datasets:`."""
    spec = config["datasets"].get(key)
    if spec is None:
        raise ValueError(f"unknown dataset {key!r}; one of {sorted(config['datasets'])}")
    return Dataset(
        key=key,
        name=spec["name"],
        kind=spec["kind"],
        root=Path(spec["root"]),
        splits=dict(spec["splits"]),
        layout=spec["layout"],
        junk=frozenset(str(j) for j in spec.get("junk") or []),
    )
