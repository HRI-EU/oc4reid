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
"""The sweep and the selection (paper, Section 5, "Protocol: leave one benchmark out").

`sweep`: every setting of every grid (config/sweep.yaml) on the training split of every
benchmark, one stream order each (seed 0), one result file per run:
`<out>/sweep/<order>/<method>/<benchmark>/<setting>.json`.

`select`: for each method, order and held-out benchmark, the setting with the highest sum of
pairwise F1 on the training splits of the other benchmarks; written as `<out>/sweep/selected.yaml`
(the form of config/selected.yaml) and `<out>/sweep/selection.md` (with the scores, and the
parameters selected at an end of their range, where a range would need extending).
"""

from __future__ import annotations

import json
from pathlib import Path

from oc4reid.experiments.grid import expand, method_orders, setting_key
from oc4reid.experiments.run import execute, out_root


def sweep_dir(config: dict) -> Path:
    return out_root(config) / "sweep"


def sweep_jobs(config: dict, grids: dict) -> list[dict]:
    """Every run of the sweep, restricted to `experiment.methods`, `.benchmarks`, `.orders`."""
    exp, root, jobs = config["experiment"], sweep_dir(config), []
    for method in exp["methods"]:
        for order in method_orders(config, method):
            spec = (grids.get(method) or {}).get(order)
            if spec is None:
                continue
            for dataset in exp["benchmarks"]:
                for s in expand(spec):
                    out = root / order / method / dataset / f"{setting_key(s)}.json"
                    jobs.append(dict(method=method, dataset=dataset, split="train", order=order,
                                     seed=0, setting=s, out=out))  # fmt: skip
    return jobs


def run_sweep(config: dict, grids: dict, progress=None) -> dict:
    """Run the sweep (resumable), then the selection."""
    jobs = sweep_jobs(config, grids)
    done = execute(config, jobs, "sweep", progress)
    return {"runs": len(jobs), "run_now": done, **select(config, grids)}


def select(config: dict, grids: dict) -> dict:
    """Leave-one-benchmark-out selection over the finished sweep runs."""
    exp, root = config["experiment"], sweep_dir(config)
    benches = list(exp["benchmarks"])
    selected: dict = {}
    rows = []
    for method in exp["methods"]:
        for order in method_orders(config, method):
            spec = (grids.get(method) or {}).get(order)
            if spec is None:
                continue
            settings = expand(spec)
            f1 = {}  # (setting key, benchmark) -> pairwise F1
            for s in settings:
                for b in benches:
                    p = root / order / method / b / f"{setting_key(s)}.json"
                    if p.exists():
                        f1[(setting_key(s), b)] = json.loads(p.read_text())["pair_f1"]
            for held in benches:
                other = [b for b in benches if b != held]
                if not other:
                    continue
                cand = [(sum(f1[(setting_key(s), b)] for b in other), i, s)
                        for i, s in enumerate(settings)
                        if all((setting_key(s), b) in f1 for b in other)]  # fmt: skip
                if not cand:
                    continue
                total, _, best = max(cand, key=lambda c: (c[0], -c[1]))  # ties: first in grid
                selected.setdefault(method, {}).setdefault(order, {})[held] = best
                rows.append((method, order, held, best, total, len(cand), len(settings),
                             at_edge(best, settings)))  # fmt: skip
    root.mkdir(parents=True, exist_ok=True)
    _write_selected(root / "selected.yaml", selected)
    _write_table(root / "selection.md", rows)
    out = {"selected": str(root / "selected.yaml"), "table": str(root / "selection.md")}
    if len(benches) < 2:  # nothing to leave one out of: the sweep report is all there is
        out["note"] = ("the selection needs at least two benchmarks; with one, only the sweep "
                       "scores and figures are written")  # fmt: skip
    return out


def at_edge(setting: dict, settings: list[dict]) -> list[str]:
    """Numeric parameters of `setting` at the lowest or highest value their grid has."""
    edge = []
    for k, v in setting.items():
        vals = sorted({s[k] for s in settings if k in s and isinstance(s[k], (int, float))})
        if isinstance(v, (int, float)) and len(vals) > 1 and v in (vals[0], vals[-1]):
            edge.append(k)
    return edge


def _flow(s: dict) -> str:
    return "{" + ", ".join(f"{k}: {v}" for k, v in s.items()) + "}"


def _write_selected(path: Path, selected: dict) -> None:
    lines = [
        "# Written by `select` (scripts/sweep.sh): the leave-one-benchmark-out settings, in",
        "# the form of config/selected.yaml. Use them with scripts/run.sh --selected <this>.",
        "",
    ]
    for method, orders in selected.items():
        lines.append(f"{method}:")
        for order, per in orders.items():
            lines.append(f"  {order}:")
            lines += [f"    {b}: {_flow(s)}" for b, s in per.items()]
    path.write_text("\n".join(lines) + "\n")


def _write_table(path: Path, rows: list) -> None:
    lines = [
        "# Selection (leave one benchmark out, training splits)",
        "",
        "| method | order | held out | setting | F1 sum (others) | scored / grid | at range end |",
        "|---|---|---|---|---|---|---|",
    ]
    for method, order, held, s, total, n, n_grid, edge in rows:
        lines.append(f"| {method} | {order} | {held} | {_flow(s)} | {total:.1f} | {n} / {n_grid} | "
                     f"{', '.join(edge)} |")  # fmt: skip
    path.write_text("\n".join(lines) + "\n")
