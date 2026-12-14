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
"""Check the paper's Tables 2 and 3 against the tables of a finished run.

Compares every cell of the paper's Table 2 and Table 3 (as printed, in `dev/paper_tables/`) with
`<report>/table2.tex` and `table3.tex` as written by `oc4reid run` or `oc4reid report`; bold
marks are ignored. Values that were not run (a benchmark or order
switched off) are skipped and counted. The time column (ms) depends on the machine and is
listed, not checked.

    uv run python dev/check_paper_numbers.py [--report out/report]

Exit code 1 if a row is missing or a cell differs.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(tex: str, after: str = "") -> tuple[list[str], dict[str, list[str]]]:
    """Header and rows (label -> cells) of the first tabular after `after`."""
    body = tex[tex.index(after) :] if after else tex
    body = body[body.index("\\begin{tabular}") :].split("\\end{tabular}")[0]
    head, out = [], {}
    for line in body.splitlines():
        if "&" not in line or "multicolumn" in line:
            continue
        cells = [
            re.sub(r"\\textbf\{([^}]*)\}", r"\1", c).strip() for c in line.rstrip("\\ ").split("&")
        ]
        if not head:
            head = cells
        else:
            out[cells[0]] = cells[1:]
    return head, out


def _parts(cell: str) -> list[str]:
    """'57.7 (44.1)' -> ['57.7', '44.1']; a single value stays one part."""
    m = re.fullmatch(r"(.*?)\s*\((.*)\)", cell)
    return [m.group(1).strip(), m.group(2).strip()] if m else [cell.strip()]


checked, skipped = [0], [0]


BENCHMARKS = ("Duke", "Market", "MARS")


def compare(name: str, paper: tuple, ours: tuple, problems: list[str]) -> None:
    """Compare by column name. The report may hold fewer benchmarks; the means over the
    benchmarks are compared only when it holds all three."""
    head, p_rows = paper
    o_head, o_rows = ours
    all_benchmarks = all(b in o_head for b in BENCHMARKS)
    for label, cells in p_rows.items():
        row = o_rows.get(label)
        if row is None:
            if all_benchmarks:
                problems.append(f"{name}: no row '{label}' in the report")
            else:
                skipped[0] += len(cells)
            continue
        got = dict(zip(o_head[1:], row, strict=True))
        for col, want in zip(head[1:], cells, strict=True):
            have = got.get(col)
            if have is None or (col not in BENCHMARKS and not all_benchmarks):
                skipped[0] += len(_parts(want))  # benchmark not run, or a mean over fewer
                continue
            if col == "ms":
                if want != have:
                    print(f"  {name} {label}: ms paper {want}, this machine {have} (not checked)")
                continue
            for w, h in zip(_parts(want), _parts(have), strict=True):
                if h == "--":  # not run (order switched off)
                    skipped[0] += 1
                elif w != h:
                    problems.append(f"{name} {label} {col}: paper {want}, report {have}")
                else:
                    checked[0] += 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--report", type=Path, default=ROOT / "out/report")
    a = ap.parse_args()
    problems: list[str] = []
    for name, paper, after, mine in (
        ("Table 2", "dev/paper_tables/table2.tex", "", "table2.tex"),
        ("Table 3", "dev/paper_tables/table3.tex", "", "table3.tex"),
    ):
        p = rows((ROOT / paper).read_text(), after)
        o = rows((a.report / mine).read_text())
        compare(name, p, o, problems)
        print(f"{name}: {len(p[1])} rows")
    if problems:
        print(f"\n{len(problems)} problem(s):\n" + "\n".join(f"  - {x}" for x in problems))
        return 1
    print(f"All {checked[0]} values match; {skipped[0]} not run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
