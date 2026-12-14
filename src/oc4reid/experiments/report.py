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
"""Tables and figures from finished runs; nothing is run here.

From the final run (`<out>/run`), into `<out>/report/`:
- `table2.tex|.md`  the main comparison (paper, Table 2): pairwise F1 per test split, tracklet order
  (random order), mean over the benchmarks, B^3 F1, identities per true person (lowest over the
  benchmarks), run time per observation;
- `table3.tex|.md`  the ablation (paper, Table 3);
- `memory_share.pdf|.png`   mean pairwise F1 against the stored share (paper, Figure 4);
- `f1_over_stream.pdf|.png` pairwise F1 as the stream grows (paper, Figure 5);
- `numbers.json`  every cell, with its runs.

From the sweep (`<out>/sweep`), into `<out>/sweep/report/`:
- `scores.md`  the training pairwise F1 of every setting, per method and order;
- `f1_vs_threshold.pdf|.png`  per benchmark, each method's best training F1 at each threshold.

A cell whose runs are not all finished is left empty ("--").
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from oc4reid.experiments.final import run_path
from oc4reid.experiments.grid import expand, setting_key
from oc4reid.experiments.run import out_root
from oc4reid.metrics import score

MAIN = ["ours", "self_adaptive", "running_mean", "exemplar_set", "multi_prototype",
        "ema_template", "last_k_mean"]  # fmt: skip
REFERENCE = ["all_observations"]
ABLATION = ["ours", "ours_no_ltm", "ours_no_stm", "ours_no_split"]
SHORT = {"duke_video": "Duke", "market1501": "Market", "mars": "MARS"}
#: Figure styles (colour, marker): ours blue, the closest state of the art orange.
STYLE = {
    "ours": ("#1f5fbf", "*"), "self_adaptive": ("#eb6834", "P"),
    "running_mean": ("#555555", "^"), "exemplar_set": ("#2a9d8f", "o"),
    "multi_prototype": ("#555555", "D"), "ema_template": ("#555555", "v"),
    "last_k_mean": ("#8e5bd0", "s"),
}  # fmt: skip
#: Label offsets in the memory figure (points), as in the paper.
LABEL_AT = {
    "ours": (-7, -2), "self_adaptive": (5, -3), "running_mean": (-2, 6), "exemplar_set": (8, -1),
    "multi_prototype": (5, 3), "ema_template": (5, -3), "last_k_mean": (-5, -3),
}  # fmt: skip
STREAM_METHODS = {"ours": "#1f5fbf", "self_adaptive": "#eb6834", "running_mean": "#555555",
                  "multi_prototype": "#2a9d8f"}  # fmt: skip
FRACS = np.linspace(0.05, 1.0, 20)


# --- the final run ------------------------------------------------------------------------------


def collect(config: dict, selected: dict) -> dict:
    """`{(method, order, benchmark): [result per seed]}` of the finished final runs (all seeds)."""
    exp, cells = config["experiment"], {}
    for method in config["methods"]:
        for order in ("tracklet", "random"):
            for ds in exp["benchmarks"]:
                setting = ((selected.get(method) or {}).get(order) or {}).get(ds)
                if setting is None:
                    continue
                paths = [run_path(config, order, method, ds, setting, s) for s in exp["seeds"]]
                if all(p.exists() for p in paths):
                    cells[(method, order, ds)] = [json.loads(p.read_text()) for p in paths]
    return cells


def summary(cells: dict, method: str, order: str, benches: list[str]) -> dict | None:
    """Means over the seeds per benchmark, then over the benchmarks; None if a cell is missing."""
    rows = [cells.get((method, order, b)) for b in benches]
    if any(r is None for r in rows):
        return None
    per = {b: {k: float(np.mean([r[k] for r in rs])) for k in
               ("pair_f1", "bcubed_f1", "ids_per_person", "stored", "n_frames", "ms_per_frame")}
           for b, rs in zip(benches, rows, strict=True)}  # fmt: skip
    return {
        "per_benchmark": per,
        "f1_std_max": max(float(np.std([r["pair_f1"] for r in rs])) for rs in rows),
        "mean_f1": float(np.mean([per[b]["pair_f1"] for b in benches])),
        "bcubed_f1": float(np.mean([per[b]["bcubed_f1"] for b in benches])),
        "ids_lowest": min(per[b]["ids_per_person"] for b in benches),
        "ms": float(np.mean([per[b]["ms_per_frame"] for b in benches])),
        "stored_pooled_pct": 100
        * sum(per[b]["stored"] for b in benches)
        / sum(per[b]["n_frames"] for b in benches),
    }


def _fmt(v: float | None, digits: int = 1) -> str:
    return "--" if v is None else f"{v:.{digits}f}"


def _ms(v: float | None) -> str:
    if v is None:
        return "--"
    return f"{v:.2f}" if v < 0.1 else f"{v:.1f}" if v < 10 else f"{v:.0f}"


def table2(config: dict, cells: dict) -> tuple[str, str, dict]:
    benches = config["experiment"]["benchmarks"]
    S = {(m, o): summary(cells, m, o, benches) for m in MAIN + REFERENCE
         for o in ("tracklet", "random")}  # fmt: skip

    def val(m, o, col):
        s = S[(m, o)]
        if s is None:
            return None
        return s["per_benchmark"][col]["pair_f1"] if col in benches else s[col]

    one = len(benches) == 1  # one benchmark: no mean column; B3 and IDs are that benchmark's
    cols = [*benches, *([] if one else ["mean_f1"]), "bcubed_f1"]
    best = {(c, o): max((v for m in MAIN if (v := val(m, o, c)) is not None), default=None)
            for c in cols for o in ("tracklet", "random")}  # fmt: skip

    def cell(m, c, tex):
        parts = []
        for o in ("tracklet", "random"):
            v = val(m, o, c)
            s = _fmt(v)
            if tex and v is not None and m in MAIN and best[(c, o)] is not None \
                    and round(v, 1) == round(best[(c, o)], 1):  # fmt: skip
                s = f"\\textbf{{{s}}}"
            parts.append(s)
        return f"{parts[0]} ({parts[1]})"

    def ids(m):
        t, r = S[(m, "tracklet")], S[(m, "random")]
        return f"{_fmt(t and t['ids_lowest'])} ({_fmt(r and r['ids_lowest'])})"

    over = f"{SHORT.get(benches[0], benches[0])} " if one else ""
    head = ["method", *(SHORT.get(b, b) for b in benches), *([] if one else ["mean F1"]),
            f"{over}B$^3$ F1", f"{over}IDs", "ms"]  # fmt: skip
    tex_rows, md_rows = [], []
    ran = [m for m in MAIN + REFERENCE if S[(m, "tracklet")] or S[(m, "random")]]  # rows with runs
    for m in ran:
        label = config["methods"][m]["label"]
        ms = _ms(S[(m, "tracklet")] and S[(m, "tracklet")]["ms"])
        tex_rows.append([label, *(cell(m, c, True) for c in cols), ids(m), ms])
        md_rows.append([label.replace("$K$", "K"), *(cell(m, c, False) for c in cols), ids(m), ms])
    tex = _tex_table(head, tex_rows, split_before=len([m for m in ran if m in MAIN]))
    md = _md_table(head, md_rows)
    numbers = {f"{m}|{o}": S[(m, o)] for (m, o) in S}
    return tex, md, numbers


def table3(config: dict, cells: dict) -> tuple[str, str, dict]:
    benches = config["experiment"]["benchmarks"]
    S = {m: summary(cells, m, "tracklet", benches) for m in ABLATION}
    cols = [*benches, *([] if len(benches) == 1 else ["mean_f1"])]

    def val(m, c):
        s = S[m]
        return None if s is None else (s["per_benchmark"][c]["pair_f1"] if c in benches else s[c])

    best = {c: max((v for m in ABLATION if (v := val(m, c)) is not None), default=None)
            for c in cols}  # fmt: skip
    mean = [] if len(benches) == 1 else ["mean"]
    head = ["variant", *(SHORT.get(b, b) for b in benches), *mean]
    tex_rows, md_rows = [], []
    for m in (m for m in ABLATION if S[m]):  # rows with runs
        vals = [val(m, c) for c in cols]
        tex_rows.append([config["methods"][m]["label"]] + [
            f"\\textbf{{{_fmt(v)}}}" if v is not None and round(v, 1) == round(best[c], 1)
            else _fmt(v) for v, c in zip(vals, cols, strict=True)])  # fmt: skip
        md_rows.append([config["methods"][m]["label"], *(_fmt(v) for v in vals)])
    return _tex_table(head, tex_rows), _md_table(head, md_rows), {m: S[m] for m in ABLATION}


def _tex_table(head: list[str], rows: list[list[str]], split_before: int | None = None) -> str:
    lines = ["\\begin{tabular}{l" + "c" * (len(head) - 1) + "}", "  \\hline",
             "  " + " & ".join(head) + " \\\\", "  \\hline"]  # fmt: skip
    for i, r in enumerate(rows):
        if split_before is not None and i == split_before:
            lines.append("  \\hline")
        lines.append("  " + " & ".join(r) + " \\\\")
    lines += ["  \\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def _md_table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    return plt


def _save(fig, path: Path) -> list[str]:
    fig.tight_layout(pad=0.3)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    return [str(path.with_suffix(".pdf")), str(path.with_suffix(".png"))]


def memory_figure(config: dict, numbers: dict, path: Path) -> list[str]:
    """Mean pairwise F1 against the stored vectors (pooled share): filled tracklet order, open
    random order, linked."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for m in MAIN:
        t, r = numbers.get(f"{m}|tracklet"), numbers.get(f"{m}|random")
        if t is None:
            continue
        colour, marker = STYLE[m]
        size = 9 if m == "ours" else 4.5
        x, y = t["stored_pooled_pct"], t["mean_f1"]
        ax.plot(x, y, marker, color=colour, ms=size)
        off = LABEL_AT.get(m, (5, 3))
        ax.annotate(
            config["methods"][m]["label"],
            (x, y),
            fontsize=6,
            xytext=off,
            textcoords="offset points",
            ha="left" if off[0] >= -2 else "right",
        )
        if r is not None:
            ax.plot([x, r["stored_pooled_pct"]], [y, r["mean_f1"]], "-", color=colour, lw=0.6,
                    alpha=0.6)  # fmt: skip
            ax.plot(r["stored_pooled_pct"], r["mean_f1"], marker, color=colour, mfc="white",
                    ms=size)  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("stored vectors (% of all observations, pooled)")
    ax.set_ylabel("mean pairwise F1")
    ax.grid(alpha=0.25, lw=0.5)
    return _save(fig, path)


def prefix_f1(npz: Path) -> np.ndarray:
    """Pairwise F1 of the labels given on arrival over growing prefixes of the stream."""
    z = np.load(npz)
    ident, gt, junk = z["ident"], z["gt"].astype(str), [str(j) for j in z["junk"]]
    return np.array([score(ident[: int(round(f * len(ident)))],
                           gt[: int(round(f * len(ident)))], junk)["pair_f1"]
                     for f in FRACS])  # fmt: skip


def stream_figure(config: dict, selected: dict, path: Path) -> list[str]:
    """Pairwise F1 as the stream grows (tracklet order): mean over the benchmarks, band: range
    over the stream orders."""
    exp = config["experiment"]
    plt = _plt()
    plt.rcParams.update({"font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    for m, colour in STREAM_METHODS.items():
        per_seed = []
        for seed in exp["seeds"]:
            curves = []
            for ds in exp["benchmarks"]:
                setting = ((selected.get(m) or {}).get("tracklet") or {}).get(ds)
                p = None if setting is None else run_path(config, "tracklet", m, ds, setting, seed)
                if p is None or not p.with_suffix(".npz").exists():
                    break
                curves.append(prefix_f1(p.with_suffix(".npz")))
            else:
                per_seed.append(np.mean(curves, axis=0))
        if len(per_seed) != len(exp["seeds"]):
            continue
        r = np.array(per_seed)
        ax.fill_between(100 * FRACS, r.min(0), r.max(0), color=colour, alpha=0.18, linewidth=0)
        ax.plot(100 * FRACS, r.mean(0), color=colour, linewidth=1.5,
                label=config["methods"][m]["label"])  # fmt: skip
    ax.set_xlabel("stream observed (%)")
    ax.set_ylabel("mean pairwise F1")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right")
    return _save(fig, path)


def report_final(config: dict, selected: dict) -> dict:
    out = out_root(config) / "report"
    out.mkdir(parents=True, exist_ok=True)
    cells = collect(config, selected)
    t2_tex, t2_md, n2 = table2(config, cells)
    t3_tex, t3_md, n3 = table3(config, cells)
    (out / "table2.tex").write_text(t2_tex)
    (out / "table2.md").write_text(t2_md)
    (out / "table3.tex").write_text(t3_tex)
    (out / "table3.md").write_text(t3_md)
    (out / "numbers.json").write_text(json.dumps({"table2": n2, "table3": n3}, indent=1))
    files = [str(out / f) for f in ("table2.tex", "table2.md", "table3.tex", "table3.md",
                                    "numbers.json")]  # fmt: skip
    files += memory_figure(config, n2, out / "memory_share")
    files += stream_figure(config, selected, out / "f1_over_stream")
    return {"cells_finished": len(cells), "files": files, "table2": t2_md, "table3": t3_md}


# --- the sweep ----------------------------------------------------------------------------------


def report_sweep(config: dict, grids: dict) -> dict:
    """Training scores of every swept setting, and F1 against the threshold."""
    exp, root = config["experiment"], out_root(config) / "sweep"
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    benches = exp["benchmarks"]
    md = ["# Sweep: pairwise F1 on the training splits (seed 0)", ""]
    best_at_tau: dict = {}  # (method, benchmark) -> {tau: best F1} (tracklet order)
    for method in exp["methods"]:
        for order in ("tracklet", "random"):
            spec = (grids.get(method) or {}).get(order)
            if spec is None:
                continue
            rows = []
            for s in expand(spec):
                f1 = []
                for b in benches:
                    p = root / order / method / b / f"{setting_key(s)}.json"
                    f1.append(json.loads(p.read_text())["pair_f1"] if p.exists() else None)
                    tau = s.get("tau_assign")
                    if order == "tracklet" and tau is not None and f1[-1] is not None:
                        d = best_at_tau.setdefault((method, b), {})
                        d[tau] = max(d.get(tau, 0.0), f1[-1])
                rows.append([setting_key(s), *(_fmt(v) for v in f1)])
            md += [f"## {method}, {order} order", "",
                   _md_table(["setting", *(SHORT.get(b, b) for b in benches)], rows)]  # fmt: skip
    (out / "scores.md").write_text("\n".join(md))
    plt = _plt()
    fig, axes = plt.subplots(1, len(benches), figsize=(2.4 * len(benches), 2.2), squeeze=False)
    for ax, b in zip(axes[0], benches, strict=True):
        for method in exp["methods"]:
            d = best_at_tau.get((method, b))
            if not d or method not in STYLE:
                continue
            taus = sorted(d)
            ax.plot(taus, [d[t] for t in taus], marker=STYLE[method][1], color=STYLE[method][0],
                    ms=3, lw=1, label=config["methods"][method]["label"])  # fmt: skip
        ax.set_title(SHORT.get(b, b) + " (train)")
        ax.set_xlabel("threshold $\\tau$")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0][0].set_ylabel("best pairwise F1")
    axes[0][-1].legend(frameon=False, fontsize=5.5)
    files = [str(out / "scores.md"), *_save(fig, out / "f1_vs_threshold")]
    return {"files": files}
