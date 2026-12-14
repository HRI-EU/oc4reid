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
"""The final run: every method at its selected setting (config/selected.yaml, or the sweep's own
`<out>/sweep/selected.yaml`) on the test split of every benchmark, in `experiment.seeds` stream
orders. One result file per run,
`<out>/run/<order>/<method>/<benchmark>/<setting>/s<seed>.json`, with the labels next to it
(`.npz`) for the curve over the stream.
"""

from __future__ import annotations

from pathlib import Path

from oc4reid.experiments.grid import method_orders, setting_key
from oc4reid.experiments.run import execute, out_root


def run_path(config: dict, order: str, method: str, dataset: str, setting: dict, seed: int) -> Path:
    root = out_root(config) / "run" / order / method / dataset
    return root / setting_key(setting) / f"s{seed}.json"


def final_jobs(config: dict, selected: dict) -> tuple[list[dict], list[str]]:
    """The runs, and what is missing from `selected` (skipped)."""
    exp = config["experiment"]
    jobs, missing = [], []
    for method in exp["methods"]:
        for order in method_orders(config, method):
            for dataset in exp["benchmarks"]:
                setting = ((selected.get(method) or {}).get(order) or {}).get(dataset)
                if setting is None:
                    missing.append(f"{method} {order} {dataset}")
                    continue
                for seed in exp["seeds"]:
                    out = run_path(config, order, method, dataset, setting, seed)
                    jobs.append(dict(method=method, dataset=dataset, split="test",
                                     order=order, seed=int(seed), setting=dict(setting),
                                     out=out, labels=True))  # fmt: skip
    return jobs, missing


def run_final(config: dict, selected: dict, progress=None) -> dict:
    jobs, missing = final_jobs(config, selected)
    done = execute(config, jobs, "final run", progress)
    return {"runs": len(jobs), "run_now": done, "missing_settings": missing}
