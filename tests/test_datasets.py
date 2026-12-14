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
"""`data.datasets`: how each layout forms tracklets, the paths per dataset and split, the
overrides, and the junk that is fed but not scored."""

from __future__ import annotations

from pathlib import Path

import pytest

from oc4reid.cli.config import load_config
from oc4reid.data.datasets import FEATURE_TAG, get_dataset
from oc4reid.data.shards import CAMERA, id_of_key
from oc4reid.experiments.grid import run_settings
from oc4reid.experiments.run import features_dir


def touch(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def test_market_pseudo_tracklets_by_person_camera_sequence_in_frame_order(tmp_path: Path):
    root = tmp_path / "market"
    for name in ("0002_c1s1_000551_01.jpg", "0002_c1s1_000451_03.jpg", "0002_c2s1_000100_01.jpg",
                 "-1_c1s1_000401_03.jpg", "0000_c3s2_000010_02.jpg", "Thumbs.db"):  # fmt: skip
        touch(root / "bounding_box_train" / name)
    cfg = load_config(None, [f"datasets.market1501.root={root}"])
    trs = get_dataset(cfg, "market1501").tracklets("train")
    assert list(trs) == ["-1_c1s1", "0000_c3s2", "0002_c1s1", "0002_c2s1"]
    assert [p.name for p in trs["0002_c1s1"]] == [
        "0002_c1s1_000451_03.jpg",
        "0002_c1s1_000551_01.jpg",
    ]
    assert [id_of_key(k) for k in trs] == ["-1", "0000", "0002", "0002"]


def test_mars_and_duke_layouts(tmp_path: Path):
    mars = tmp_path / "mars"
    for name in (
        "0001/0001C1T0001F002.jpg",
        "0001/0001C1T0001F001.jpg",
        "00-1/00-1C6T0005F001.jpg",
    ):
        touch(mars / "bbox_test" / name)
    duke = tmp_path / "duke"
    touch(duke / "gallery/0002/2197/0002_C1_F0001_X.jpg")
    cfg = load_config(None, [f"datasets.mars.root={mars}", f"datasets.duke_video.root={duke}"])
    m = get_dataset(cfg, "mars").tracklets("test")
    assert list(m) == ["00-1_C6T0005", "0001_C1T0001"]  # "-" sorts before digits
    assert [p.name for p in m["0001_C1T0001"]] == ["0001C1T0001F001.jpg", "0001C1T0001F002.jpg"]
    assert (
        id_of_key("00-1_C6T0005") == "00-1" and CAMERA.search("00-1C6T0005F001.jpg").group(1) == "6"
    )
    assert list(get_dataset(cfg, "duke_video").tracklets("test")) == ["0002_2197"]
    with pytest.raises(FileNotFoundError, match="download.sh"):
        get_dataset(cfg, "duke_video").tracklets("train")


def test_features_folder_per_benchmark_and_split():
    cfg = load_config()
    assert features_dir(cfg, "duke_video", "test") == (
        Path("data/features/DukeMTMC-VideoReID") / FEATURE_TAG / "gallery"
    )
    assert get_dataset(cfg, "market1501").junk == {"-1", "0000"}
    with pytest.raises(ValueError, match="unknown dataset"):
        get_dataset(cfg, "cuhk03")


def test_the_benchmark_sets_its_published_values_below_the_selected_setting():
    cfg = load_config()
    s = run_settings(cfg, "self_adaptive", "market1501", {"tau": 2.0})
    assert s == {"l": 9, "dbscan_min_samples": 5, "tau": 2.0}
    assert run_settings(cfg, "self_adaptive", "market1501", {"l": 3})["l"] == 3
    assert run_settings(cfg, "self_adaptive", "duke_video", {}) == {}  # published l = 20


def test_a_mapping_on_the_command_line_is_a_mapping():
    cfg = load_config(None, ["experiment.extra={a: 1}"])
    assert cfg["experiment"]["extra"] == {"a": 1}


def test_drive_links_become_direct_downloads_with_their_resource_key():
    from oc4reid.data.download import drive_url

    u = drive_url("https://drive.google.com/file/d/0Babc/view?resourcekey=0-key&usp=sharing")
    assert u == ("https://drive.usercontent.google.com/download?id=0Babc&export=download"
                 "&confirm=t&resourcekey=0-key")  # fmt: skip
    assert drive_url("https://drive.google.com/uc?id=xyz").endswith(
        "id=xyz&export=download&confirm=t"
    )
    assert drive_url("https://example.org/a.zip") is None
