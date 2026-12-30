# Running FedSOAR experiments

Start with the [CPU example](../README.md#quick-start). The environment used for the local smoke test is recorded in [requirements-tested.txt](../requirements-tested.txt). For a GPU, install a compatible PyTorch and torchvision pair before installing the project. Use `--set experiment.device=cpu` to force CPU execution.

## Data preparation

- CIFAR-100 and STL-10 use the labeled torchvision splits under `data/`. The default configs request the download if needed. Use `--set data.download=false` with an existing copy.
- For Tiny-ImageNet, run `python scripts/download_tiny_imagenet.py --destination data` or point `data.root` at the extracted `tiny-imagenet-200` directory. Keep the official training directories and `val/val_annotations.txt`. The labeled validation images supply the held-out test set.
- For Digits-Five, provide labeled images under `data/digits-five/<domain>/<split>/<digit>/`. Domains are `mnist`, `mnist-m`, `svhn`, `usps` and `synthdigits`. Each contains `train` and `test`, each with directories `0` through `9`. Images are resized to 28 × 28 RGB and normalized with channel means and standard deviations of 0.5.
- For OOD training, torchvision reads SVHN's training split under `<data.root>/svhn`. Enable `data.download` or provide the training file there. Exporting the event plan does not need SVHN images.

The [split generator](STRUCTURED_PARTITIONS.md) uses zero-based indices. The local test and training indices refer to different data sources. Test images never enter local SGD, client summaries or graph construction. Splits generated for one ordering of the images must be kept with that ordering.

## Stress scenarios

Use one `data.stress` option with a structured configuration. The examples export the plans alone. Replace `partition` with `train` and `--output` with `--run-dir` to train.

```bash
fedsoar partition --config configs/cifar100.yaml --set data.stress=replacement --output runs/replacement
fedsoar partition --config configs/cifar100.yaml --set data.stress=shift --output runs/shift
fedsoar partition --config configs/cifar100.yaml --set data.stress=ood --output runs/ood
```

| Scenario | Schedule and implementation |
|---|---|
| Replacement | After every 20 completed rounds, rotate 40 of 200 active clients with the reserve from a pool of 240. Reallocate retiring clients' samples within the same group and block. Bootstrap incoming summaries and retain other clients' caches. |
| Label shift | At rounds 101, 126, 151 and 176, transfer a cumulative 5%, 10%, 15% and 20% of each client's mass toward adjacent blocks. Exchange samples across paired clients to keep assignments disjoint. Clients in the middle group exchange neighboring B and D samples. |
| OOD | From round 151, a seeded set of 40 clients replaces 5% of local SGD minibatch examples with resized SVHN images and random labels in the current class range. Integer rounding carries the residual into later batches. The underlying training partition and evaluation set stay fixed. |

For a shift, `stress.json` contains the new training and held-out indices at each event. In replacement runs, `participants` denotes active slots and `identities` records the clients that occupied those slots.

## Comparing weight rules

FedSOAR uses `fedsoar.hybrid_mode=regls` in all benchmark configs and in the smoke test. For a matched comparison, keep the dataset, partition, schedule, seed and optimization settings identical. Choose separate experiment names for each rule.

```bash
fedsoar train --config configs/cifar100.yaml --set experiment.name=cifar-fedsoar --set experiment.seed=0
fedsoar train --config configs/cifar100.yaml --set experiment.name=cifar-legacy --set experiment.seed=0 --set fedsoar.hybrid_mode=adaptive
fedsoar train --config configs/cifar100.yaml --set experiment.name=cifar-equal --set experiment.seed=0 --set fedsoar.hybrid_mode=fixed --set fedsoar.initial_omega=0.5
```

The historical `adaptive` rule minimizes the mean mixed discrepancy and updates before graph construction. The `fixed`, `jsd_only` and `mmd_only` controls keep their original behavior. Start FedSOAR training from initialization. Reuse the historical configuration only for replaying previous runs and evaluating the ablation. The loader compares the entire resolved configuration, including the mode, before resuming. To resume an earlier adaptive checkpoint, specify the original experiment name and settings with `--set fedsoar.hybrid_mode=adaptive`. Keep historical summaries in a separate directory. The summarizer rejects a mix of modes, including unlabelled historical summaries, in one experiment group.

## Seeds, checkpoints and outputs

The default sampling sequence uses seed + 202, independently of client SGD. The RFF projection and phases use seed + 101. The GMM uses seed + 303. The batch order, model initialization, partition and event schedule are reproducible for a fixed environment and configuration. Numerical libraries and GPU kernels can introduce variation.

```bash
fedsoar train --config configs/smoke.yaml --run-dir runs/small
fedsoar train --config configs/smoke.yaml --run-dir runs/resumed --resume runs/small/checkpoints/round-0001.pt
python scripts/run_seeds.py --config configs/cifar100.yaml --start 0 --count 50 --dry-run
python scripts/summarize_runs.py --root runs --experiment cifar100-structured-fedsoar --output runs/aggregate.json
```

Use a fresh output directory for a new run. Resume with the same configuration and dataset version. A checkpoint includes the classifier, client caches, structural model, optimizer and RNG state. Keep generated checkpoints, local sample indices and run logs private.

- `config.json` and `implementation_manifest.json` record resolved settings, environment and parameter count.
- `metrics.csv` records the full-test balanced accuracy, micro accuracy, equally weighted local accuracy, losses and mixture shares on evaluation rounds.
- `round_times.csv` records every round, including weight diagnostics on update rounds. Timing includes local training, summary computation, structural refresh and aggregation. The simulator runs clients sequentially and excludes evaluation and network transport.
- `summary.json` gives the terminal accuracy, curve statistics and timing. Digits-Five includes ARI and NMI using the domain IDs only after training.
- The seed summary uses sample standard deviations and two-sided Student t intervals for at least two completed runs. Accuracy fractions are stored in JSON and displayed as percentages in the table. Choose different experiment names when varying conditions.

The synthetic tests check mechanics and do not establish the benchmark accuracy or timing reported in the paper.
