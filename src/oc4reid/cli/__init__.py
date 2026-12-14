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
"""The command line: a front end and nothing more.

It parses arguments, resolves configuration and dispatches to ``oc4reid.cli.commands``, where
every command is a pure-Python function. Every multi-word option is registered under both
spellings, so ``--data-dir`` and ``--data_dir`` are one option. ``--json`` prints a command's
return value; progress and warnings go to stderr, so stdout stays parseable.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

from oc4reid.cli import commands
from oc4reid.cli.config import ConfigError, load_config
from oc4reid.cli.progress import Progress


def _both(name: str) -> list[str]:
    """``--data-dir`` and ``--data_dir``: neither spelling is wrong at the prompt."""
    if not name.startswith("--"):
        return [name]
    body = name[2:]
    alt = body.replace("-", "_") if "-" in body else body.replace("_", "-")
    return [name] if alt == body else [name, "--" + alt]


def _opt(p: argparse.ArgumentParser, *names: str, **kw: Any) -> None:
    flags: list[str] = []
    for n in names:
        for f in _both(n):
            if f not in flags:
                flags.append(f)
    p.add_argument(*flags, **kw)


def _common(p: argparse.ArgumentParser) -> None:
    """The options every command shares."""
    _opt(p, "--config", default=None, help="config YAML (default: config/config.yaml if present)")
    _opt(
        p,
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value; repeatable",
    )
    _opt(p, "--json", action="store_true", help="print the result as JSON on stdout")


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="oc4reid",
        description="rebuild the experiments of the paper: download, extract, sweep, run, report",
    )
    sub = root.add_subparsers(dest="command", required=True)

    def cmd(name: str, help: str, scope: bool = True) -> argparse.ArgumentParser:  # noqa: A002
        p = sub.add_parser(name, help=help)
        _common(p)
        if scope:  # what to cover: each overrides `experiment.<name>` of the configuration
            _opt(p, "--methods", help="comma-separated methods (config: experiment.methods)")
            _opt(p, "--benchmarks", help="comma-separated benchmarks (experiment.benchmarks)")
            _opt(p, "--orders", help="tracklet,random (experiment.orders)")
            _opt(p, "--seeds", help="comma-separated stream orders of the final run")
            _opt(p, "--workers", type=int, help="runs in parallel (experiment.workers)")
            _opt(
                p,
                "--quick",
                action="store_true",
                help="about experiment.quick_tracklets tracklets per split; results in out/quick",
            )
        return p

    p = cmd("download", "the models and the benchmarks (or how to get them)")
    _opt(p, "--no-models", action="store_true", help="only check / fetch the benchmarks")
    cmd("extract", "per-frame descriptors of every benchmark split (resumable)")
    p = cmd("sweep", "every grid setting on the training splits, then the selection (resumable)")
    _opt(p, "--grids", default=str(commands.SWEEP_GRIDS), help="the grids (config/sweep.yaml)")
    p = cmd("select", "leave-one-benchmark-out selection over the finished sweep")
    _opt(p, "--grids", default=str(commands.SWEEP_GRIDS), help="the grids (config/sweep.yaml)")
    p = cmd("run", "the selected settings on the test splits, then the report (resumable)")
    _opt(
        p,
        "--selected",
        default=str(commands.SELECTED),
        help="settings file (default config/selected.yaml)",
    )
    p = cmd("report", "tables and figures from finished runs (runs nothing)")
    _opt(p, "--source", choices=["run", "sweep"], default="run", help="final run or sweep")
    _opt(p, "--selected", default=str(commands.SELECTED), help="the settings of the final run")
    _opt(p, "--grids", default=str(commands.SWEEP_GRIDS), help="the grids (config/sweep.yaml)")
    return root


def _apply_scope(config: dict, args: argparse.Namespace) -> None:
    """Command-line choices of what to cover override `experiment.*`."""
    exp = config["experiment"]
    for name in ("methods", "benchmarks", "orders"):
        v = getattr(args, name, None)
        if v:
            items = [x.strip() for x in v.split(",") if x.strip()]
            known = config["methods"] if name == "methods" else \
                config["datasets"] if name == "benchmarks" else ("tracklet", "random")  # fmt: skip
            bad = [x for x in items if x not in known]
            if bad:
                raise ConfigError(f"unknown {name} {bad}; one of {sorted(known)}")
            exp[name] = items
    if getattr(args, "seeds", None):
        exp["seeds"] = [int(x) for x in args.seeds.split(",")]
    if getattr(args, "workers", None):
        exp["workers"] = args.workers
    if getattr(args, "quick", False):
        exp["quick"] = True


def _jsonable(v: Any) -> Any:
    if isinstance(v, (datetime, date, Path)):
        return str(v)
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_jsonable(x) for x in v]
    return v


def _emit(result: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(_jsonable(result), indent=1))
        return
    for k, v in result.items():
        if k in ("table2", "table3"):
            print(f"\n{k}:\n{v}")
        elif k == "benchmarks":
            for b in v:
                print(f"{b['benchmark']}: {b['status']}")
                if b["status"] == "missing" and b.get("how"):
                    print(f"  {b['how']}")
        elif isinstance(v, list) and v and isinstance(v[0], str):
            print(f"{k}:")
            for x in v:
                print(f"  {x}")
        else:
            print(f"{k}: {json.dumps(_jsonable(v)) if isinstance(v, (dict, list)) else v}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    progress = Progress()
    try:
        config = load_config(args.config, args.set)
        _apply_scope(config, args)
        cmd = args.command
        if cmd == "download":
            result = commands.download(config, models=not args.no_models)
        elif cmd == "extract":
            result = commands.extract(config, progress=progress)
        elif cmd == "sweep":
            result = commands.sweep(config, grids=Path(args.grids), progress=progress)
        elif cmd == "select":
            result = commands.select(config, grids=Path(args.grids))
        elif cmd == "run":
            result = commands.run(config, selected=Path(args.selected), progress=progress)
        elif cmd == "report":
            result = commands.report(config, source=args.source, selected=Path(args.selected),
                                     grids=Path(args.grids))  # fmt: skip
        else:  # pragma: no cover
            raise ConfigError(f"unknown command {cmd!r}")
    except (ConfigError, FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"oc4reid {args.command}: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted; finished runs are kept, re-run to continue", file=sys.stderr)
        return 130
    _emit(result, args.json)
    if cmd == "download":
        return 0 if all(b["status"] != "missing" for b in result["benchmarks"]) else 1
    return 0
