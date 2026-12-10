# CSE 242 Assignment 5: Latent Structure and Cell Types in the Human Brain Cell Atlas

Do the components of a Gaussian mixture model recover the 31 "superclusters" (broad cell types)
of the Human Brain Cell Atlas, and are the nuclei a neural network misclassifies the ones the
GMM is unsure about? The report is `report.pdf` (source: `writeup.tex`). The assignment handout
is `ASSIGNMENT.md`.

The EM algorithm, the network's forward and backward passes and Adam are written by hand in
`Assignment5_starter.py`. PyTorch is used there only as a GPU array library, with autograd off.

## Reproduce everything

```bash
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` runs every step below in order and saves what each script prints in `logs/`.
The `logs/` in this repository are from the runs the report is based on, so after a rerun
`git diff logs/` shows any difference. Stages can be run one at a time:

```bash
./run_all.sh data          # download and preprocess
./run_all.sh gmm           # Part 2
./run_all.sh nn            # Part 3 and the Part 4 network variants
./run_all.sh checks        # Part 3.4
./run_all.sh experiments   # Part 4, validation split
./run_all.sh test          # the one test-set evaluation
```

Each stage needs the outputs of the stages before it.

## Dataset access

Human Brain Cell Atlas v1.0, Siletti et al., "Transcriptomic diversity of cell types across the
adult human brain", Science 2023 (doi:10.1126/science.add7046). Public, no login needed.

`download_data.py` fetches it from CZ CELLxGENE Discover, collection
`283d65eb-dd53-496d-adb7-7570c7caa443`. It takes the 105 per-dissection `.h5ad` files, which
hold every nucleus once (3,369,219 nuclei, about 38 GB), and puts them in `data/hbca/`. It
needs `curl`, checks every file against the size the server reports, and can be rerun after an
interruption: finished files are skipped and partial ones resumed.

`preprocess.py` turns the raw counts into 50 PCA features per nucleus and writes
`data/processed/features.npz` (features, split, supercluster, cluster, donor, region and sample
of every nucleus). The train/validation/test split is by 10x sample, 70/15/15 within each brain
region, with a fixed seed. Gene selection, scaling and PCA are fit on the training split only.

`data/` is not in the repository. Everything after preprocessing only reads
`data/processed/features.npz` (about 0.7 GB).

## Environment

- Python 3.12. Package versions are pinned in `requirements.txt` (numpy, scipy, torch, h5py,
  scikit-learn, matplotlib, tqdm).
- Run on Linux with one NVIDIA RTX 3090 Ti (24 GB), 12 CPU cores and 46 GB of RAM. The code
  falls back to the CPU when there is no GPU; it is then much slower, and a different device
  can change the last digits of the results.
- Disk: about 38 GB for the raw data and 5 GB for `data/processed/`.
- Time on that machine, without the data stage: about 27 minutes in total (GMM 6, networks 8, experiments 12).

## Steps, commands and outputs

All commands are run from this folder. Outputs are relative to it; `{seed}` is 0, 1 or 2.

| Report | Command | Output |
|---|---|---|
| 1.2, 1.3 | `python download_data.py` | `data/hbca/*.h5ad` (105 files) |
| 1.3 | `python -I preprocess.py` | `data/processed/features.npz`, `preprocessing.npz` |
| 2.2 | `python run_gmm_sweep.py` | `data/processed/gmm_sweep.npz`, `fig_gmm_sweep.png` |
| 2.3 | `python run_gmm.py 31 0` | `data/processed/gmm_k31_seed0.npz` |
| 3.3, 4.1 | `python run_nn.py 31 {seed} {variant}` | `data/processed/nn_{variant}_seed{seed}.npz` (weights), `nn_history_...npz`, `fig_nn_training_{variant}_seed{seed}.png` |
| 3.4 | `python sanity_checks.py {seed}` | printed only |
| 4.1, 4.2 | `python run_baselines.py 0` | `data/processed/baselines_seed0.npz` |
| 4.2 | `python error_analysis.py 0` | `data/processed/error_analysis_seed0.npz`, `fig_error_analysis_seed0.png` |
| 4.2 | `python run_probe.py 0` | `data/processed/probe_seed0.npz`, `fig_probe_seed0.png` |
| 4.2 | `python run_donor_holdout.py {seed}` | `data/processed/donor_holdout_seed{seed}.npz` |
| 5 | `python run_gmm_classifier.py` | `data/processed/gmm_classifier.npz` |
| 4.1 | `python run_test.py` | `data/processed/test_results.npz` |

Notes on `run_nn.py`:

- `{variant}` is `base`, `one_hidden`, `gmm_features` or `class_weighted`. For `base` the file
  names have no variant in them (`nn_seed0.npz`, `fig_nn_training_seed0.png`).
- It calls `plt.show()` after every epoch. Run it with `MPLBACKEND=Agg` (as `run_all.sh` does)
  or it waits for the plot window to be closed. It also writes `loss_fig.png` in the current
  folder.
- `gmm_features`, `error_analysis.py` and `run_probe.py` need `gmm_k31_seed0.npz` from
  `run_gmm.py`. `run_baselines.py`, `error_analysis.py`, `run_probe.py`,
  `run_donor_holdout.py` and `run_test.py` need the base network weights.

## Expected results

The numbers the scripts should print, as in the report. On the machine above, reruns with the
same seed give identical results.

| Where | Quantity | Value |
|---|---|---|
| `logs/preprocess.log` | nuclei in train / validation / test | 2,342,143 / 525,387 / 501,689 |
| `logs/gmm_sweep.log` | validation log-likelihood, K = 31, seeds 0 to 2 | -67.89 ± 0.11 |
| `logs/gmm_sweep.log` | adjusted Rand index, K = 31 | 0.546 ± 0.019 |
| `logs/sanity_checks_seed0.log` | worst relative gradient error | 1.07e-07 |
| `logs/sanity_checks_seed0.log` | largest difference from autograd | 4.44e-16 |
| `logs/sanity_checks_seed0.log` | loss after overfitting 64 nuclei | 1.49e-05, accuracy 1.000 |
| `logs/nn_base_seed{0,1,2}.log` | best validation macro-F1 | 0.9722, 0.9718, 0.9745 |
| `logs/nn_one_hidden_seed*.log` | validation macro-F1, mean ± std | 0.9719 ± 0.0001 |
| `logs/nn_gmm_features_seed*.log` | validation macro-F1, mean ± std | 0.9732 ± 0.0011 |
| `logs/nn_class_weighted_seed*.log` | best validation macro-F1 | 0.9436, 0.9423, 0.9523 |
| `logs/baselines_seed0.log` | logistic regression, validation accuracy / macro-F1 | 0.9780 / 0.9514 |
| `logs/error_analysis_seed0.log` | network errors on validation | 5,839 (1.11%) |
| `logs/error_analysis_seed0.log` | Spearman, component purity vs error rate | -0.878 |
| `logs/probe_seed0.log` | supercluster probe accuracy, input to hidden 3 | 0.978, 0.986, 0.989, 0.989 |
| `logs/donor_holdout_seed0.log` | accuracy on held-out donor H18.30.002 | 0.9915 |
| `logs/gmm_classifier.log` | GMM as classifier, K = 31, accuracy / macro-F1 | 0.825 / 0.545 |
| `logs/test_results.log` | base network, test accuracy / macro-F1 | 0.9880 ± 0.0007 / 0.9685 ± 0.0012 |

The mean ± standard deviation rows over network seeds are computed from the three per-seed
values in the logs.

## Files

| File | What it is |
|---|---|
| `Assignment5_starter.py` | `GaussianMixtureEM`, `Adam`, `SimpleNeuralNetwork` (the from-scratch code) |
| `download_data.py`, `preprocess.py` | data download and preprocessing |
| `run_gmm_sweep.py`, `run_gmm.py` | Part 2 |
| `run_nn.py`, `sanity_checks.py` | Part 3 |
| `run_baselines.py`, `error_analysis.py`, `run_probe.py`, `run_donor_holdout.py`, `run_gmm_classifier.py`, `run_test.py` | Part 4 |
| `run_all.sh` | runs all of the above in order |
| `logs/` | what every script printed in the runs behind the report |
| `Assignment5_starter_numpy.py`, `run_nn_numpy.py` | my first NumPy version of the network, kept for reference. Not used for any result. `run_nn_numpy.py` writes to the same weight file as `run_nn.py`, so do not run it in between |
| `requirements.txt` | package versions |
| `writeup.tex`, `fig_*.png` | report source and figures |

## Test set

The test split is read by `run_test.py` only. It was run once, after every model and setting
had been fixed on the validation split.
