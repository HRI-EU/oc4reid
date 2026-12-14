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
"""Grids (config/sweep.yaml), selected settings (config/selected.yaml) and the settings a run
gets: the method's defaults, the benchmark's published values for it, then the grid point or pick.
"""

from __future__ import annotations

import itertools
from pathlib import Path

from ruamel.yaml import YAML

ORDERS = ("tracklet", "random")


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return YAML(typ="safe").load(f) or {}


def expand(spec: dict | list) -> list[dict]:
    """The settings of one grid (see config/sweep.yaml), in a fixed order, without duplicates; a
    list of grids is their union."""
    if isinstance(spec, list):
        out, seen = [], set()
        for part in spec:
            for s in expand(part):
                if setting_key(s) not in seen:
                    seen.add(setting_key(s))
                    out.append(s)
        return out
    variants = [dict(v) for v in spec.get("variants") or [{}]]
    for name, values in (spec.get("vary") or {}).items():
        variants += [{name: v} for v in values]
    thresholds = [dict(t) for t in spec.get("thresholds") or [{}]]
    cross = spec.get("cross") or {}
    names = list(cross)
    out, seen = [], set()
    for v, t, *vals in itertools.product(variants, thresholds, *cross.values()):
        s = {**v, **t, **dict(zip(names, vals, strict=True))}
        k = setting_key(s)
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def setting_key(setting: dict) -> str:
    """A setting as a file name: `name-value` pairs, sorted by name (`{}`: `defaults`)."""
    return "_".join(f"{k}-{setting[k]}" for k in sorted(setting)) or "defaults"


def method_orders(config: dict, method: str) -> list[str]:
    """The stream orders a method runs in: `experiment.orders`, cut by the method's own `orders`."""
    own = config["methods"][method].get("orders") or ORDERS
    return [o for o in config["experiment"]["orders"] if o in own]


def run_settings(config: dict, method: str, dataset: str, setting: dict) -> dict:
    """What the implementation gets: defaults < the benchmark's published values < `setting`."""
    m = config["methods"][method]
    bench = (config["datasets"][dataset].get("method_defaults") or {}).get(method) or {}
    return {**(m.get("defaults") or {}), **bench, **setting}
