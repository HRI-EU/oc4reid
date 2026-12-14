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
"""One run: one method with one setting on one stream (benchmark, split, order, seed), scored.

The stream (paper, Section 5): the tracklets of the split in a random order drawn from the seed,
the frames of each tracklet in order (`tracklet`), or all frames of the split interleaved at random
(`random`). Every method sees the same stream and answers each observation on arrival, on one CPU
thread. The scores leave out the benchmark's junk ids (fed, never scored) and count an unassigned
observation (self-adaptive gallery) as its own identity:

- pairwise precision, recall, F1 over all pairs of observations (same person / same identity);
- B^3 F1; identities per true person; stored vectors at the end as a share of all observations;
- run time per observation (ms).

The result is one JSON file, written atomically; `labels` also saves each observation's identity
and person (`.npz` next to it) for the curve over the stream.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from oc4reid.data.datasets import FEATURE_TAG
from oc4reid.data.shards import (
    fed_order,
    frame_permutation,
    id_of_key,
    load_casao_inputs,
    load_frames,
    tracklet_keys,
)
from oc4reid.experiments.grid import run_settings
from oc4reid.methods import IMPLS, NEEDS_VISIBILITY
from oc4reid.metrics import score

KP_THRESH = 0.5  # a keypoint counts as visible at score >= this (self-adaptive gallery, Eq. 2)


def features_dir(config: dict, dataset: str, split: str) -> Path:
    """`<paths.features>/<benchmark name>/<extractor>/<split folder>`."""
    ds = config["datasets"][dataset]
    return Path(config["paths"]["features"]) / ds["name"] / FEATURE_TAG / ds["splits"][split]


def load_stream(config: dict, dataset: str, split: str, order: str, seed: int, impl: str):
    """The stream: descriptors (and visibility for the self-adaptive gallery) and the person of
    every observation, in the order observed."""
    exp = config["experiment"]
    fdir = features_dir(config, dataset, split)
    keys = fed_order(fdir, seed)
    if exp.get("quick"):  # every k-th tracklet (the same for every seed), in the stream's order
        every = tracklet_keys(fdir)
        subset = set(every[:: max(1, len(every) // int(exp["quick_tracklets"]))])
        keys = [k for k in keys if k in subset]
    vis = None
    if impl in NEEDS_VISIBILITY:  # float64, as the reference implementation
        X, R, n_per = load_casao_inputs(fdir, keys, KP_THRESH)
        X, vis = np.concatenate(X), np.concatenate(R)
    else:
        X, n_per = load_frames(fdir, keys)
        X = np.asarray(X, dtype=np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    gt = np.repeat(np.array([id_of_key(k) for k in keys]), n_per)
    if order == "random":
        perm = frame_permutation(n_per, seed)
        X, gt = X[perm], gt[perm]
        vis = vis[perm] if vis is not None else None
    return X, vis, gt


def run_one(config: dict, method: str, dataset: str, split: str, order: str, seed: int,
            setting: dict, out: Path, labels: bool = False, progress=None) -> dict:  # fmt: skip
    """Run `method` with `setting` on one stream; write and return the result (`out`, JSON)."""
    m = config["methods"][method]
    impl = m["impl"]
    settings = run_settings(config, method, dataset, setting)
    X, vis, gt = load_stream(config, dataset, split, order, seed, impl)
    with threadpool_limits(limits=1):  # one thread, like every method compared
        t0 = time.perf_counter()
        if impl in NEEDS_VISIBILITY:
            ident, stored = IMPLS[impl](X, settings, progress, visibility=vis)
        else:
            ident, stored = IMPLS[impl](X, settings, progress)
        wall = time.perf_counter() - t0
    junk = config["datasets"][dataset].get("junk") or []
    keep = ~np.isin(gt, list(junk))
    n = len(gt)
    result = {
        "method": method,
        "dataset": dataset,
        "split": split,
        "order": order,
        "seed": seed,
        "setting": setting,
        "settings": settings,
        "quick": bool(config["experiment"].get("quick")),
        "n_frames": n,
        **score(ident, gt, junk),
        # identities per true person, on arrival like every score (unassigned: none)
        "ids_per_person": len(np.unique(ident[keep][ident[keep] >= 0]))
        / max(len(np.unique(gt[keep])), 1),
        "stored": int(stored),
        "stored_pct": 100 * stored / max(n, 1),
        "wall_s": round(wall, 2),
        "ms_per_frame": 1000 * wall / max(n, 1),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    if labels:
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ident=ident.astype(np.int64), gt=gt, junk=np.array(junk, str))
        os.replace(tmp, out.with_suffix(".npz"))
    tmp = out.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out)
    return result


def out_root(config: dict) -> Path:
    """Where results go: `paths.out`, or `<paths.out>/quick` in quick mode (kept apart)."""
    root = Path(config["paths"]["out"])
    return root / "quick" if config["experiment"].get("quick") else root


def _job(args):
    config, job = args
    run_one(config, **job)
    return job


def execute(config: dict, jobs: list[dict], phase: str, progress=None) -> int:
    """Run `jobs` (keyword arguments of `run_one`) on `experiment.workers` processes; a job whose
    result file exists is skipped, so an interrupted call continues where it stopped. Returns the
    number of runs done now."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    todo = [j for j in jobs if not Path(j["out"]).exists()]
    if progress is not None:
        progress.start(f"{phase} ({len(jobs) - len(todo)} of {len(jobs)} done before)", len(todo))
    workers = max(1, int(config["experiment"].get("workers") or 1))
    failed = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = {ex.submit(_job, (config, j)): j for j in todo}
        for f in as_completed(futs):
            j = futs[f]
            name = f"{j['order']} {j['method']} {j['dataset']} {Path(j['out']).stem}"
            try:
                f.result()
            except Exception as e:  # noqa: BLE001 -- one failed run must not stop the others
                failed.append(f"{name}: {e}")
            if progress is not None:
                progress.step(name)
    if progress is not None:
        progress.done()
    if failed:
        raise RuntimeError(f"{len(failed)} run(s) failed:\n" + "\n".join(failed))
    return len(todo)
