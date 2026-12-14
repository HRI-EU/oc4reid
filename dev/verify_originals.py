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
"""Do our baseline runners give what the original code gives? (step 1 of the validation plan)

The original repositories (`baseline_repos/`) are trackers or video pipelines; only their appearance
memory is a baseline here. Their memory code is taken verbatim from their files -- importable
modules are imported, functions inside modules that import a tracking stack (PyTorch, Kalman filter,
detector) are read from the source with `ast` and executed alone -- and driven by the online loop
every method shares: the observation joins the identity of the best score if it reaches the
threshold, else founds a new one. The identities are compared frame by frame with our runners on the
same stream (real features, a prefix of a training stream).

    uv run python dev/verify_originals.py [--dataset duke_video] [--tracklets 40]
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

REPOS = Path(__file__).resolve().parents[2] / "baseline_repos"


def source_of(path: Path, qualname: str) -> str:
    """The verbatim source of a function or method (`Class.method`) in a file."""
    tree = ast.parse(path.read_text())
    parts = qualname.split(".")
    nodes = tree.body
    node = None
    for p in parts:
        node = next(n for n in nodes if getattr(n, "name", None) == p)
        nodes = getattr(node, "body", [])
    return ast.get_source_segment(path.read_text(), node)


def load_function(path: Path, qualname: str, namespace: dict):
    """Execute one function's verbatim source in `namespace` and return it."""
    src = source_of(path, qualname)
    lines = src.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    code = "\n".join(line[indent:] for line in lines)
    exec(compile(code, f"{path}:{qualname}", "exec"), namespace)
    return namespace[qualname.split(".")[-1]]


def online(X: np.ndarray, tau: float, score, add, found) -> np.ndarray:
    """The loop every method shares: best score >= tau joins, else a new identity."""
    ident = np.empty(len(X), np.int64)
    m = 0
    for i, x in enumerate(X):
        j = -1
        if m:
            s = score(x, m)
            b = int(np.argmax(s))
            if s[b] >= tau:
                j = b
        if j < 0:
            found(x, m)
            j, m = m, m + 1
        else:
            add(x, j)
        ident[i] = j
    return ident


# --- originals ------------------------------------------------------------------------------


def deepsort_exemplar(X: np.ndarray, tau: float, k: int) -> np.ndarray:
    """DeepSORT's `NearestNeighborDistanceMetric` (cosine, budget = k), imported unchanged. All
    identities stay active (DeepSORT drops the samples of deleted tracks; re-identification after
    an absence needs them)."""
    sys.path.insert(0, str(REPOS / "deep_sort"))
    from deep_sort.nn_matching import NearestNeighborDistanceMetric

    sys.path.pop(0)
    metric = NearestNeighborDistanceMetric("cosine", 1.0 - tau, budget=k)
    ids: list[int] = []

    def score(x, m):
        return 1.0 - metric.distance(x[None, :], ids)[:, 0]

    def add(x, j):
        metric.partial_fit(x[None, :], np.array([j]), ids)

    def found(x, m):
        ids.append(m)
        metric.partial_fit(x[None, :], np.array([m]), ids)

    return online(X, tau, score, add, found)


def jde_ema(X: np.ndarray, tau: float, alpha: float) -> np.ndarray:
    """JDE's `STrack.update_features` (EMA of the normalised features), verbatim; scored by the
    cosine to the smoothed feature, as JDE's `matching.embedding_distance`."""
    f = load_function(
        REPOS / "Towards-Realtime-MOT/tracker/multitracker.py",
        "STrack.update_features",
        {"np": np},
    )
    tracks: list[types.SimpleNamespace] = []

    def new_track(x):
        t = types.SimpleNamespace(smooth_feat=None, alpha=alpha, features=[])
        f(t, x.astype(np.float64).copy())
        return t

    def score(x, m):
        return np.array([t.smooth_feat @ x for t in tracks])

    def add(x, j):
        f(tracks[j], x.astype(np.float64).copy())

    def found(x, m):
        tracks.append(new_track(x))

    return online(X, tau, score, add, found)


def strongsort_ema(X: np.ndarray, tau: float, alpha: float) -> np.ndarray:
    """StrongSORT's `Track.update` with `--EMA` (the feature part; the Kalman update is stubbed),
    verbatim; one feature per track (`nn_budget = 1`), scored by the cosine to it."""
    opt = types.SimpleNamespace(EMA=True, EMA_alpha=alpha)
    f = load_function(
        REPOS / "StrongSORT/deep_sort/track.py",
        "Track.update",
        {"np": np, "opt": opt, "TrackState": types.SimpleNamespace(Tentative=0, Confirmed=1)},
    )
    kf = types.SimpleNamespace(update=lambda mean, cov, xyah, conf: (mean, cov))
    tracks: list[types.SimpleNamespace] = []

    def det(x):
        return types.SimpleNamespace(
            feature=x.astype(np.float64), to_xyah=lambda: None, confidence=1.0
        )

    def score(x, m):
        return np.array([t.features[-1] @ x for t in tracks])

    def add(x, j):
        f(tracks[j], det(x))

    def found(x, m):
        x = x.astype(np.float64)
        tracks.append(
            types.SimpleNamespace(
                features=[x / np.linalg.norm(x)], kf=kf, mean=None, covariance=None,
                hits=1, time_since_update=0, state=0, _n_init=3,
            )
        )  # fmt: skip

    return online(X, tau, score, add, found)


def cofc_mean(X: np.ndarray, sim_thresh: float) -> np.ndarray:
    """COFC's `ClustersShots` (running mean, similarity 4 - mean squared Euclidean distance to the
    mean), verbatim through `cluster_online`, one observation per track and no constraints. Shims:
    the face-detection and plotting modules COFC imports are stubs, `cv2.imwrite` is a no-op (COFC
    saves the face crops), and the new-cluster mean is allocated with the descriptor's dimension
    (COFC hard-codes FaceNet's 128)."""
    sys.path.insert(0, str(REPOS / "COFC"))

    class _Stub(types.ModuleType):  # face detection, plotting, I/O: unused here
        def __getattr__(self, name):
            return lambda *a, **k: True

    for mod in ("cv2", "dlib", "openface", "face_feats", "matplotlib", "matplotlib.pyplot"):
        sys.modules.setdefault(mod, _Stub(mod))
    sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]
    import cluster_utils

    sys.path.pop(0)
    d = X.shape[1]

    class _Np(types.ModuleType):
        def __getattr__(self, name):
            return getattr(np, name)

        @staticmethod
        def zeros(shape, *a, **k):
            return np.zeros(d if shape == 128 else shape, *a, **k)

    cluster_utils.np = _Np("np")
    with tempfile.TemporaryDirectory() as tmp:
        cl = cluster_utils.ClustersShots(sim_thresh, savePath=tmp)
        ident = np.empty(len(X), np.int64)
        for i, x in enumerate(X):
            face = types.SimpleNamespace(feat=x.astype(np.float64), fno=i, img=None)
            ident[i] = cl.cluster_online([[face]], np.zeros((1, 1)))[0]
    return ident


# --- ours -----------------------------------------------------------------------------------


def ours(X: np.ndarray, settings: dict) -> np.ndarray:
    """Our implementation of a baseline on the same stream (methods.centroid / .exemplar)."""
    from oc4reid.methods import centroid, exemplar

    if settings["mode"] == "exemplar":
        return exemplar.stream(X, settings)[0]
    return centroid.stream(X, settings)[0]


def stream(features_dir: Path, tracklets: int) -> np.ndarray:
    from oc4reid.data.shards import fed_order, load_frames

    X, _ = load_frames(features_dir, fed_order(features_dir, 0, tracklets))
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def same_partition(a: np.ndarray, b: np.ndarray) -> float:
    """Share of frames whose identity agrees after relabelling (identities are numbered in order of
    foundation in both, so equal partitions have equal labels)."""
    return float(np.mean(a == b))


def main() -> None:
    from oc4reid.cli.config import load_config
    from oc4reid.experiments.run import features_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="duke_video")
    ap.add_argument("--tracklets", type=int, default=40)
    a = ap.parse_args()
    fd = features_dir(load_config(None), a.dataset, "train")
    X = stream(fd, a.tracklets)
    out = {"dataset": a.dataset, "frames": len(X), "checks": []}
    for tau in (0.7, 0.8):
        for name, theirs, mine in (
            ("exemplar set / DeepSORT", deepsort_exemplar(X, tau, 10),
             ours(X, {"mode": "exemplar", "tau_assign": tau, "buffer_k": 10})),
            ("EMA template / JDE", jde_ema(X, tau, 0.9),
             ours(X, {"mode": "ema", "tau_assign": tau, "ema_alpha": 0.9})),
            ("EMA template / StrongSORT", strongsort_ema(X, tau, 0.9),
             ours(X, {"mode": "ema", "tau_assign": tau, "ema_alpha": 0.9})),
            ("running mean / COFC, ours euclidean", cofc_mean(X, 2.0 + 2.0 * tau),
             ours(X, {"mode": "mean", "tau_assign": tau, "distance": "euclidean"})),
            ("running mean / COFC, ours cosine (differs by design)", cofc_mean(X, 2.0 + 2.0 * tau),
             ours(X, {"mode": "mean", "tau_assign": tau})),
        ):  # fmt: skip
            r = {"baseline": name, "tau": tau, "agree": same_partition(theirs, mine),
                 "ids_theirs": int(theirs.max() + 1), "ids_ours": int(mine.max() + 1)}  # fmt: skip
            out["checks"].append(r)
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
