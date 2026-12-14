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
"""One Python function per CLI command; the CLI only parses, resolves the configuration and
prints. Long work reports into an injected `Progress` and persists as it goes (re-running
continues where it stopped).

    download   the models and the benchmarks (or how to get them)
    extract    per-frame descriptors of every benchmark split (resumable)
    sweep      every grid setting on the training splits, then `select`
    select     leave-one-benchmark-out selection over the finished sweep
    run        the selected settings on the test splits, then `report`
    report     tables and figures from the final run (or `--source sweep`)
"""

from __future__ import annotations

import os
from pathlib import Path

from oc4reid.experiments.grid import load_yaml

SWEEP_GRIDS = Path("config") / "sweep.yaml"
SELECTED = Path("config") / "selected.yaml"


def download(config: dict, *, models: bool = True) -> dict:
    from oc4reid.data.download import download as _download

    return _download(config, list(config["experiment"]["benchmarks"]), models=models)


def extract(config: dict, *, progress=None) -> dict:
    """Write the missing feature shards of the train and test split of every benchmark whose
    images are in place; a benchmark without them is skipped (download says how to get it)."""
    from oc4reid.data.datasets import get_dataset
    from oc4reid.data.download import check_benchmark, osnet_weights, torch_home
    from oc4reid.experiments.run import features_dir
    from oc4reid.features.extract import extract_tracklets, features_complete

    os.environ.setdefault("TORCH_HOME", str(torch_home(config).resolve()))
    out = []
    for key in config["experiment"]["benchmarks"]:
        ds = get_dataset(config, key)
        images = check_benchmark(config, key)
        for split in ("train", "test"):
            fdir = features_dir(config, key, split)
            if features_complete(fdir):
                out.append({"benchmark": key, "split": split, "status": "complete"})
                continue
            if images[split]["images"] != images[split]["expected"]:
                out.append({"benchmark": key, "split": split,
                            "status": "skipped: images not in place (see download)"})  # fmt: skip
                continue

            def report(i, n, item, _phase=f"extract {key} {split}"):
                if progress is not None:
                    if progress.total != n or progress.phase != _phase:
                        progress.start(_phase, n)
                    progress.n = i - 1
                    progress.step(item)

            r = extract_tracklets(ds.tracklets(split), fdir, osnet_weights(config),
                                  min_size=int(config["extract"]["min_size"]),
                                  batch_size=int(config["extract"]["batch_size"]),
                                  progress=report)  # fmt: skip
            if progress is not None and progress.total:
                progress.done()
            out.append({"benchmark": key, "split": split, "status": "extracted", **r})
    return {"splits": out}


def sweep(config: dict, *, grids: Path = SWEEP_GRIDS, progress=None) -> dict:
    from oc4reid.experiments.report import report_sweep
    from oc4reid.experiments.sweep import run_sweep

    g = load_yaml(grids)
    result = run_sweep(config, g, progress)
    return {**result, **report_sweep(config, g)}


def select(config: dict, *, grids: Path = SWEEP_GRIDS) -> dict:
    from oc4reid.experiments.sweep import select as _select

    return _select(config, load_yaml(grids))


def run(config: dict, *, selected: Path = SELECTED, progress=None) -> dict:
    from oc4reid.experiments.final import run_final

    sel = load_yaml(selected)
    result = run_final(config, sel, progress)
    return {**result, **report(config, selected=selected)}


def report(config: dict, *, source: str = "run", selected: Path = SELECTED,
           grids: Path = SWEEP_GRIDS) -> dict:  # fmt: skip
    from oc4reid.experiments.report import report_final, report_sweep

    if source == "sweep":
        return report_sweep(config, load_yaml(grids))
    return report_final(config, load_yaml(selected))
