# oc4reid

Code for the paper "Open-World Person Re-Identification as Online Clustering" by Joerg
Deigmoeller, Pavel Smirnov and Julian Eggert (VISAPP 2027). A stream of person crops arrives
unlabelled, one crop at a time. Each method has to name an identity for every crop on arrival,
while keeping a small gallery of stored descriptors. The repository rebuilds every number, table
and figure of the paper from scratch: download, descriptor extraction, parameter sweep, final
run, report.

## Quick run: Market-1501

These commands reproduce the Market-1501 column of Tables 2 and 3. The download fetches
only Market-1501; MARS and DukeMTMC-VideoReID have to be placed by hand, see Download below.

```
scripts/install.sh                             # Python packages
scripts/download.sh                            # models and Market-1501; other benchmarks are downloaded by hand, see below
scripts/run.sh --benchmarks market1501         # the paper's settings, then tables and figures
uv run python dev/check_paper_numbers.py       # compare out/report with the paper
```

Running the full experiments is described below.

## 1. Install

Requires [uv](https://docs.astral.sh/uv/); it fetches Python 3.12/3.13 if needed.

## 2. Download

The OsNet weights (MSMT17) and the keypoint-RCNN weights are downloaded into
data/models/. The benchmarks go into data/benchmarks/, and the command checks each image count
against config/config.yaml. Only Market-1501 is downloaded; for a benchmark that is missing,
the script prints where to get it and where it goes. Descriptors are extracted for every
benchmark whose images are in place.

This repository contains no benchmark data. Each benchmark is obtained from its authors and
used under their terms; read them on the project page before you download.

| benchmark | source | done by download.sh | expected layout and images |
|---|---|---|---|
| Market-1501 | authors' project page, zheng-lab-anu.github.io/Project/project_reid.html | downloads Market-1501-v15.09.15.zip from the Google Drive link in config/config.yaml and unpacks it | data/benchmarks/Market-1501-v15.09.15/bounding_box_train/ (12936), bounding_box_test/ (19732) |
| MARS | authors' project page, zheng-lab-anu.github.io/Project/project_mars.html | checks only; download bbox_train.zip and bbox_test.zip yourself and unpack both into data/benchmarks/Mars/ | data/benchmarks/Mars/bbox_train/ (509914), bbox_test/ (681089) |
| DukeMTMC-VideoReID | none: withdrawn by its authors, together with DukeMTMC | checks only | data/benchmarks/DukeMTMC-VideoReID/train/ (369656), gallery/ (445764) |

DukeMTMC-VideoReID is no longer distributed by its authors, and this repository does not point
to copies. If you hold a copy obtained under the original terms, place it as shown.

The full experiments need all three benchmarks. Once MARS and DukeMTMC-VideoReID are in place,
run scripts/download.sh again: it checks them and extracts their descriptors.

## 3. Run

Runs the paper's settings (config/selected.yaml) on the test splits of all three benchmarks,
three stream seeds each, then writes the report to out/report/:

- table2: main comparison;
- table3: ablation;
- memory_share: F1 against stored vectors;
- f1_over_stream: F1 along the stream;
- numbers.json: every number behind them.

Tables come as .tex and .md, figures as .pdf and .png. To draw the tables and figures
again without running anything: uv run oc4reid report (from the final run) or
uv run oc4reid report --source sweep.

```
scripts/run.sh
uv run python dev/check_paper_numbers.py   # compare out/report with the paper
```

## 4. Sweep

Optional. Runs every setting of config/sweep.yaml on the training splits (stream seed 0). It
then selects one setting per held-out benchmark: the setting with the highest sum of training
F1 over the other two benchmarks (leave one benchmark out; test data is never used for
selection). Output in out/sweep/:

- selected.yaml: the chosen settings;
- selection.md: the scores behind each choice, with a flag for picks at a grid edge;
- report/: scores and F1 against the threshold.

To run the final settings from your own sweep instead of the paper's:

```
scripts/sweep.sh
scripts/run.sh --selected out/sweep/selected.yaml
```

## Choosing what to run

These switches apply to download.sh (benchmarks only), run.sh and sweep.sh. What runs is set
in experiment: of config/config.yaml; each entry can be overridden on the command line:

| option | config | default |
|---|---|---|
| --methods ours,running_mean | experiment.methods | all 11 (7 methods, the reference, 3 ablations) |
| --benchmarks market1501 | experiment.benchmarks | duke_video,market1501,mars |
| --orders tracklet | experiment.orders | tracklet,random |
| --seeds 0 | experiment.seeds | 0,1,2 (run only; the sweep uses seed 0) |
| --workers 4 | experiment.workers | 2 |
| --quick | experiment.quick | off: about 100 tracklets per split, results in out/quick/ |
| --set KEY=VALUE | any value | e.g. --set paths.out=/scratch/out |

To set a switch once instead of on every call, edit experiment:, for example
benchmarks: [market1501]. Each method uses one entry in methods: of config/config.yaml, which
names its implementation and defaults. Its grid is in config/sweep.yaml, whose header explains
the grid syntax.

### Compute

These figures are estimates from the measured time per observation (single core):

- full sweep: 1650 runs on about 0.9 M training observations per setting, roughly 200 CPU hours;
- final run: 171 runs, roughly a day on one core.

The reference "all observations" is the slowest method (about 23 ms per observation); our method
and most baselines take about 1 ms. With --workers N, runs go in parallel. A run on MARS or
DukeMTMC-VideoReID needs up to about 7 GB of memory, so choose N such that N times 7 GB fits
into the machine's memory. For the time column (ms) of Table 2, run with --workers 1 on an
otherwise idle machine.

## Repository

```
config/       config.yaml (paths, what to run, benchmarks, methods), sweep.yaml (grids),
              selected.yaml (the paper's settings)
scripts/      the four steps above
src/oc4reid/
  methods/      one module per method: stream(X, settings) -> identity per observation
                (ours.py is our method; self_adaptive/ the gallery of Casao et al. 2023)
  experiments/  grid.py (grids), run.py (one run, scored), sweep.py (sweep, selection),
                final.py (final run), report.py (tables, figures)
  data/         benchmark layouts, descriptor files, downloads
  features/     OsNet descriptors and keypoints
  metrics.py    pairwise and B^3 scores
  cli/          the command line tool
dev/          checks against the paper's tables (paper_tables/) and the original baseline code
tests/        uv run pytest -q (offline, no GPU)
```

## Development

```
uv run ruff check . && uv run ruff format .
uv run pytest -q
```

## Citation

```
@inproceedings{deigmoeller2027oc4reid,
  title     = {Open-World Person Re-Identification as Online Clustering},
  author    = {Deigmoeller, Joerg and Smirnov, Pavel and Eggert, Julian},
  booktitle = {International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027}
}
```

## License

BSD 3-Clause, see LICENSE. Copyright (c) 2025, Honda Research Institute Europe GmbH. The
benchmarks and the pretrained models are not part of this repository and come under their own
terms.
