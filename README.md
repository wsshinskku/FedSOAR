# FedSOAR

**Federated Learning under Client Heterogeneity via Soft Overlap-Aware Relations**

[Algorithm](docs/IMPLEMENTATION_NOTES.md) · [Client partitions](docs/STRUCTURED_PARTITIONS.md) · [Reproducibility](docs/REPRODUCIBILITY.md)

FedSOAR learns how clients overlap in label and feature space. A server maintains a global classifier and a cache of client summaries. It estimates population cluster shares from that cache and uses them to combine updates from the clients that took part in each round.

This repository provides the FedSOAR algorithm, its component ablations, the data partition generators and the evaluation code. All reported metrics are computed from the run. The smoke configuration uses synthetic images and runs on CPU.

The default `fedsoar.hybrid_mode=regls` fits the label–feature weight to dissimilarity between uploaded model updates. It keeps the graph, VGAE, mixture and soft post-stratification pipeline intact. Earlier benchmark results used `adaptive`. Evaluate the revised rule in fresh runs before attributing any scores to it.

## Quick start

Use Python 3.10 or later. From the project root in a fresh virtual environment, run

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
python -m fedsoar partition --config configs/smoke.yaml --output runs/split
python -m fedsoar train --config configs/smoke.yaml --run-dir runs/smoke-check
```

The last two commands require no dataset download. The first creates a split without training a model. The second trains on the same assignments for two rounds and writes `metrics.csv`, `round_times.csv`, `summary.json` and checkpoints. Use a new output directory for each run.

## Data partitions

The generators in this repository produced the client partitions used in all experiments in the paper. Choose a configuration from the table. The standard experiments use 200 clients with 20 sampled uniformly without replacement per round. The [partition specification](docs/STRUCTURED_PARTITIONS.md) gives the exact five-by-five mixing matrix, class ordering and finite-pool rules.

| Dataset | Structured | Random or natural | Training samples per client |
|---|---|---|---:|
| CIFAR-100 | [Structured](configs/cifar100.yaml) | [Dirichlet](configs/cifar100-random.yaml) | 250 |
| Tiny-ImageNet | [Structured](configs/tiny-imagenet.yaml) | [Dirichlet](configs/tiny-imagenet-random.yaml) | 500 |
| STL-10 | [Structured](configs/stl10.yaml) | [Dirichlet](configs/stl10-random.yaml) | 20 |
| Digits-Five | — | [Domain-wise Dirichlet](configs/digits-five.yaml) | Equal budget from the smallest domain |

Structured clients belong to five persistent groups of 40. Groups share class blocks and use a group-specific RGB offset of strength 0.15. Random splits use a Dirichlet concentration of 0.3 by default. Digits-Five keeps each domain's images within its own 40 clients. Model inputs exclude the domain and group IDs.

```bash
fedsoar inspect-partition --config configs/cifar100.yaml
fedsoar partition --config configs/cifar100.yaml --output runs/cifar-split
fedsoar partition --config configs/cifar100-random.yaml --set data.alpha=0.1 --output runs/skew
fedsoar partition --config configs/stl10.yaml --set data.stress=shift --output runs/shift
```

Both training and standalone export use [the same generator](src/fedsoar/data/protocol.py). Each export includes the resolved configuration, client training indices in `partition.json`, held-out indices in `local_test.json`, the sampling schedule in `participation.json` and any replacement, label-shift or out-of-distribution events in `stress.json`. Indices refer to their own dataset split. Keep the dataset ordering fixed.

## From summaries to one global update

1. Before training, every client sends a smoothed label histogram and a 256-coordinate random Fourier feature mean. Participants refresh their entries with the round-start global feature extractor.
2. Every ten rounds, the server builds a symmetric 20-neighbor graph from calibrated Jensen–Shannon divergence and squared MMD, using the latest weight fitted in earlier rounds. Initially both scales have weight 0.5. It trains the variational graph autoencoder at each graph refresh. Every twenty rounds it fits a five-component Gaussian mixture to the embeddings.
3. On every round, it combines the selected clients' updates using population shares. For cluster `k`, the share is the mean of `Gamma[:, k]` across **all 200 clients**. The denominator of its local update uses only the **20 participants**. [The aggregation code](src/fedsoar/methods/aggregation.py) preserves this distinction.
4. Every five rounds, after aggregation, the server takes one projected gradient step on the [regularized squared error](docs/IMPLEMENTATION_NOTES.md#learning-the-relation-weight). The targets use pairs of already uploaded updates. The fitted weight first enters a subsequent graph refresh.

## Training and evaluation

```bash
fedsoar train --config configs/cifar100.yaml --set experiment.seed=0
python scripts/run_seeds.py --config configs/cifar100.yaml --count 50 --dry-run
python scripts/summarize_runs.py --root runs --experiment cifar100-structured-fedsoar --output runs/aggregate.json
```

For a matched reference, use [the legacy configuration](configs/ablation-legacy-adaptive.yaml) with the same seeds. See the [mode comparison](docs/REPRODUCIBILITY.md#comparing-weight-rules) for other datasets.

The first command launches a full 300-round run. Remove `--dry-run` from the second command to launch the full seed series in a fresh run directory. Global balanced accuracy is the mean class accuracy on the full held-out test set. Local accuracy gives each client's held-out accuracy equal weight. The summary script reports sample standard deviations and 95% confidence intervals across completed seeds.

See [experiment instructions](docs/REPRODUCIBILITY.md) for dataset layout, stress tests and resuming checkpoints. The [implementation map](docs/IMPLEMENTATION_MAP.md) links each component of the method to its source file.
