# Individual identification from macaw calls

This repository produces every result table of the paper on acoustic individual identification
in two macaw species: *Ara ambiguus* (`aa`, 8 individuals) and *Ara glaucogularis* (`ag`,
16 individuals, 8 call types). It compares embeddings from 15 pre-trained audio models and
three MFCC feature types.

Every output is a CSV file. The figures and tables of the paper are made from these files in R.

## 1. Requirements

- Python 3.11 or newer, on Linux or macOS.
- The dataset (the audio of every call). The master tables of the calls are in this
  repository, in `data/<species>/metadata/`.
- A GPU for stage 1, which extracts the embeddings. Every other stage runs on CPU.
- Network access when the environments are built and when stage 1 first downloads the
  model weights.

`run_all.sh` builds two environments with `setup.sh`. Stage 1 runs in `.venv-extraction/`,
because bacpipe pins its own versions of the numerical libraries. Every other stage runs in
`.venv-analysis/`. Each environment is built from `environment.lock/<profile>/packages.txt`,
which holds the package versions of the published run.

If a machine has no Python 3.11, `uv` installs one without administrator rights:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.11
```

## 2. How to run

```bash
./run_all.sh --data /path/to/the/dataset
```

The dataset path can also come from the `PARROT_DATA` variable or from `dataset_path` in
`config.yaml`. The path may name the dataset root or the `data` directory inside it.

To run some stages only, for example to score existing embeddings without a GPU:

```bash
./run_all.sh --stages 2-6
```

`./run_all.sh --help` lists every option. Each stage prints its duration, and the run ends
with a table of all of them.

To compute the embeddings of one model again:

```bash
.venv-extraction/bin/python src/01_extract_embeddings.py --species aa --models birdnet
```

## 3. The stages

| Stage | Script | Output |
|---|---|---|
| 0 | `00_prepare_data.py` | None. It checks the master tables and the audio. |
| 1 | `01_extract_embeddings.py` | `bacpipe_results/<species>/embeddings/` |
| 2 | `02_extract_mfcc.py` | `mfcc_results/<species>/embeddings/` |
| 3 | `03_score_frozen.py` | `results/<species>/rows.csv`, `preds.csv` |
| 4 | `04_metric_learning.py` | `results/<species>/<subset>/metric_learning/` |
| 5 | `05_diagnostics.py`, `05a_leakage_experiment.py` | `results/diagnostics/` |
| 6 | `06_finish_run.py` | `results/MANIFEST.csv`, `run_outputs/` |

- Stage 3 scores the frozen embeddings: the linear probe with the recording-grouped and the
  random split, pairwise matching, k-means clustering, the call-type classifier and the
  probe with permuted labels.
- Stage 4 scores the nearest-centroid classifier on the frozen embeddings and after two
  projection heads, and tests the detection of individuals absent from training.
- Stage 5 classifies each bird's calls by source recording, scores the learning curve, and
  varies the number of calls per recording within *A. glaucogularis*.
- Stage 6 scores one feature type twice to check that the results repeat, writes the md5 of
  every result file, and writes two archives: a summary with every table the paper reports,
  and the full results tree.

Every analysis setting is in `config.yaml`. The script header of each stage lists its input
and output files.

## 4. The split

All identification results use five folds that group the calls by `recording_id`, so the
calls of one recording are never in both the training and the test data. The master table
gives the recording of every call, and every stage reads it from there, not from the file
name. `tests/test_splits.py` checks this for every species and subset.

The subsets are set in `config.yaml`. `aa` has one subset, `all`. `ag` has `lab`, the 12
individuals recorded at one location, which is the main `ag` subset, and `all`, which adds
the four individuals recorded at other locations.

## 5. How to check a run

```bash
.venv-analysis/bin/python -m pytest tests/
```

`results/MANIFEST.csv` holds the md5 of every result file. Two runs of the same code on the
same data give the same manifest, so a difference in one line shows which file changed.

## 6. Notes on bacpipe

- bacpipe prints tracebacks from a step after the embeddings are written. They do not mean
  that the extraction failed. Stage 1 loads every file it wrote and reports the count.
- bacpipe downloads a checkpoint only when the model directory is empty, so an interrupted
  download stays broken. Stage 1 opens every checkpoint first and stops if one does not
  open. `--repair-checkpoints` deletes the broken copies, so that bacpipe downloads them again.
- The species classifier of bacpipe fails on calls shorter than one model window. Stage 1
  turns it off, because the pipeline uses only the embeddings.
- bacpipe fills a model window that the audio does not fill by repeating the audio
  (`padding: 'wrap'`). Each call is shorter than most model windows, so stage 1 sets
  `padding: 'constant'`, which fills the window with silence, as for the two speech models.
- `avesecho_passt` does not move its input to the GPU, so it runs on CPU
  (`cpu_only_models` in `config.yaml`). The TensorFlow models also run on CPU, because torch
  installs a cuDNN that TensorFlow cannot use.

## 7. For the authors

`environment.lock/` records the environment of the published run. Write it once, on the
machine that produced the results, after stage 1 has produced every embedding:

```bash
.venv-extraction/bin/python src/freeze_environment.py freeze --profile extraction
.venv-analysis/bin/python src/freeze_environment.py freeze --profile analysis
```

`run_all.sh` compares each environment with this record before every run, and stops on a
difference unless `--allow-env-drift` is given.

## Licence

MIT. See `LICENSE`.
