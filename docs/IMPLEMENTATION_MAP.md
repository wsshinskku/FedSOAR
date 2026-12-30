# FedSOAR method and experiment map

The following table links the method and evaluation protocol to the [source package](../src/fedsoar/). See [implementation notes](IMPLEMENTATION_NOTES.md) for the aggregation formula and refresh schedule.

| Component | Entry point | Check |
|---|---|---|
| Client assignment and held-out data | [partition.py](../src/fedsoar/data/partition.py), [protocol.py](../src/fedsoar/data/protocol.py) | Inspect training indices, local test indices and the participation schedule independently. |
| Replacement, label shift and out-of-domain samples | [stress.py](../src/fedsoar/data/stress.py) | Each scenario changes a structured split. The event plan uses one-based rounds. |
| Image model and local training | [mobilenet.py](../src/fedsoar/models/mobilenet.py), [client.py](../src/fedsoar/federated/client.py) | Each selected client starts with the same global weights and a fresh SGD optimizer. |
| Summary cache and round order | [trainer.py](../src/fedsoar/federated/trainer.py), [summaries.py](../src/fedsoar/methods/summaries.py) | Compare participant IDs with cache age and refresh flags. |
| Dual-scale score and graph | [relations.py](../src/fedsoar/methods/relations.py) | Check the participant-pair cosine targets, lagged projected step, symmetric edges and zero diagonal. |
| Embeddings and memberships | [vgae.py](../src/fedsoar/methods/vgae.py), [gmm.py](../src/fedsoar/methods/gmm.py) | The server uses concatenated summaries as node features. Each membership row sums to one. |
| Soft post-stratification | [server.py](../src/fedsoar/federated/server.py), [aggregation.py](../src/fedsoar/methods/aggregation.py) | Population shares include clients absent from the current update. Only participants contribute model deltas. |
| Accuracy | [metrics.py](../src/fedsoar/evaluation/metrics.py) | Global balanced accuracy averages per-class recall on the full test split. Local accuracy gives each client's held-out accuracy equal weight. |

## Benchmark profiles

The image classifier uses a MobileNetV2-Small backbone with width multiplier 0.5, 512 features, dropout 0.2 and Kaiming initialization. Training starts from scratch. Clients run five local epochs with batch size 32, momentum 0.9 and weight decay 1e-4. The initial learning rate of 0.01 follows a cosine schedule indexed by communication round.

| Profile | RGB input | Classes | Trainable parameters |
|---|---:|---:|---:|
| [CIFAR-100](../configs/cifar100.yaml) | 32 × 32 | 100 | 485,028 |
| [Tiny-ImageNet](../configs/tiny-imagenet.yaml) | 64 × 64 | 200 | 536,328 |
| [STL-10](../configs/stl10.yaml) | 96 × 96 | 10 | 438,858 |
| [Digits-Five](../configs/digits-five.yaml) | 28 × 28 | 10 | 438,858 |

The first three datasets have structured and random profiles. Digits-Five partitions each domain separately. The relation model receives no group or domain IDs. The [partition guide](STRUCTURED_PARTITIONS.md) specifies the block matrix, sample budgets, class ordering and finite-pool allocation rules.

The [ablation configurations](../configs/) restore the prior adaptive rule, fix the mixture weight, use one discrepancy scale, bypass the VGAE or harden the memberships. The no-VGAE setting fits the mixture directly to concatenated histograms and Fourier means. The hard setting assigns each client to its largest posterior component before computing population shares.

## Interpretation

Cached summaries can differ in age, and overlap alone does not guarantee a smaller aggregation error. The simulator executes clients sequentially. Timed rounds include summary computation, local training, scheduled refreshes and aggregation. They exclude bootstrap, evaluation and network latency. A smoke run checks execution only. Benchmark comparisons require the actual datasets, recorded splits and repeated runs described in the [reproducibility guide](REPRODUCIBILITY.md).
