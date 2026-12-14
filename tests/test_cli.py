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
"""oc4reid.cli: configuration layering, option spellings, each command through main(argv)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from oc4reid.cli import build_parser, main
from oc4reid.cli.config import ConfigError, apply_set, coerce, load_config
from oc4reid.cli.progress import Progress
from oc4reid.data.datasets import FEATURE_TAG
from tests.conftest import ROOT, make_shards


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def run_json(capsys, *argv: str):
    code, out, _ = run(capsys, *argv, "--json")
    return code, json.loads(out)


# ---- configuration ---------------------------------------------------------------


def test_config_file_then_set(tmp_path: Path):
    c = load_config(ROOT / "config/config.yaml", ["experiment.workers=2", "new.key=true"])
    assert c["experiment"]["workers"] == 2 and c["new"]["key"] is True
    assert c["methods"]["ours"]["defaults"]["consolidate_every"] == 5000  # the rest survives
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")


def test_set_values_are_coerced():
    assert coerce("42") == 42 and coerce("4.2") == 4.2 and coerce("true") is True
    assert coerce("null") is None and coerce("text") == "text" and coerce("[a, b]") == ["a", "b"]
    c: dict = {}
    apply_set(c, "a.b.c=3")
    assert c == {"a": {"b": {"c": 3}}}
    with pytest.raises(ConfigError):
        apply_set(c, "no-equals")


def test_every_multiword_option_has_both_spellings():
    parser = build_parser()
    sub = next(a for a in parser._actions if hasattr(a, "choices") and a.choices)
    for name, p in sub.choices.items():
        for action in p._actions:
            flags = [f for f in action.option_strings if f.startswith("--")]
            for f in flags:
                body = f[2:]
                if "-" in body:
                    assert "--" + body.replace("-", "_") in flags, f"{name}: {f} lacks _ spelling"
                elif "_" in body:
                    assert "--" + body.replace("_", "-") in flags, f"{name}: {f} lacks - spelling"


# ---- commands -------------------------------------------------------------------------------

GRIDS = """
ours:
  tracklet: {cross: {tau_assign: [0.5, 0.9]}}
running_mean:
  tracklet: {cross: {tau_assign: [0.5, 0.9]}}
self_adaptive:
  tracklet: {thresholds: [{tau: 2.0, epsilon: 0.8}]}
"""


def test_sweep_select_run_report_on_two_small_benchmarks(capsys, tmp_path: Path):
    """The whole pipeline on synthetic shards: two benchmarks, three methods, one order."""
    for _key, name, splits in (("market1501", "Market-1501-v15.09.15",
                               ("bounding_box_train", "bounding_box_test")),
                              ("mars", "Mars", ("bbox_train", "bbox_test"))):  # fmt: skip
        for seed, split in enumerate(splits):
            make_shards(tmp_path / "features" / name / FEATURE_TAG / split, seed=seed)
    (tmp_path / "grids.yaml").write_text(GRIDS)
    common = ["--config", str(ROOT / "config/config.yaml"),
              "--set", f"paths.features={tmp_path / 'features'}",
              "--set", f"paths.out={tmp_path / 'out'}",
              "--methods", "ours,running_mean,self_adaptive", "--benchmarks", "market1501,mars",
              "--orders", "tracklet", "--seeds", "0", "--workers", "1"]  # fmt: skip
    code, r = run_json(capsys, "sweep", *common, "--grids", str(tmp_path / "grids.yaml"))
    assert code == 0 and r["runs"] == 2 * (2 + 2 + 1) and r["run_now"] == r["runs"]
    selected = tmp_path / "out/sweep/selected.yaml"
    assert "market1501: {tau_assign:" in selected.read_text()
    code, r = run_json(capsys, "sweep", *common, "--grids", str(tmp_path / "grids.yaml"))
    assert code == 0 and r["run_now"] == 0  # resumable: nothing left to run
    code, r = run_json(capsys, "run", *common, "--selected", str(selected))
    assert code == 0 and r["runs"] == 3 * 2 and not r["missing_settings"]
    table = (tmp_path / "out/report/table2.md").read_text()
    assert "| ours |" in table and "| running mean |" in table
    assert (tmp_path / "out/report/f1_over_stream.png").exists()
    code, _, err = run(capsys, "run", *common, "--set", "broken")
    assert code == 2 and "DOTTED.KEY=VALUE" in err
    code, _, err = run(capsys, "run", *common, "--methods", "nope")
    assert code == 2 and "unknown methods" in err


def test_progress_goes_to_the_sink_not_stdout(capsys):
    stream = io.StringIO()
    p = Progress(stream=stream, every=0.0)
    p.start("sweep", 2)
    for item in ("frame 1", "frame 2"):
        p.step(item)
    p.done()
    assert "2/2 sweep frame 2" in stream.getvalue() and capsys.readouterr().out == ""
