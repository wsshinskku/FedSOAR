# Client partitions

This code generated the client partitions used in all experiments in the paper. [The partition module](../src/fedsoar/data/partition.py) builds splits from integer class IDs. A seed controls the group assignment, target proportions and shuffled example pools. Training never reads test labels. For the same dataset ordering and seed, the generated index lists can be saved and reused.

## Structured benchmarks

Each row gives the percentage of a client's examples drawn from each block. The five groups each contain 40 clients. Group assignment is fixed for the base split. The same block may supply several groups, with each example allocated once at most.

| Group | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| A | 80 | 20 | 0 | 0 | 0 |
| B | 20 | 60 | 20 | 0 | 0 |
| C | 0 | 20 | 50 | 30 | 0 |
| D | 0 | 0 | 30 | 60 | 10 |
| E | 0 | 0 | 0 | 10 | 90 |

| Dataset | A | B | C | D | E | Train images per client |
|---|---|---|---|---|---|---:|
| CIFAR-100 fine IDs | 0–19 | 20–39 | 40–59 | 60–79 | 80–99 | 250 |
| Tiny-ImageNet, ascending WordNet IDs | 0–39 | 40–79 | 80–119 | 120–159 | 160–199 | 500 |
| STL-10 | airplane, bird | car, cat | deer, dog | horse, monkey | ship, truck | 20 |

For example, a CIFAR-100 client in group C gets exactly 50 images from B, 125 from C and 75 from D. Each block's images are shuffled, then assigned without replacement. Class counts within the block may vary. All 50,000 CIFAR-100 and 100,000 Tiny-ImageNet training examples are assigned. STL-10 uses 4,000 of 5,000 labeled training examples. Its unlabeled split is unused.

The [dataset views](../src/fedsoar/data/datasets.py) apply a group-specific RGB shift of strength 0.15 to structured clients. These group identifiers describe the partition. The GMM estimates its own soft memberships from the cached summaries.

All three training budgets give integer quotas. For custom budgets, adjacent-block counts are rounded to the nearest integer and the home block supplies the remainder. A shortfall in a required pool raises an error. Smaller synthetic fixtures use 20% on each adjacent edge.

## Random and natural feature-shift benchmarks

For the random partition, each client independently draws a class profile from a symmetric Dirichlet distribution with concentration 0.3 by default. The split uses no synthetic color shift. To vary label skew, change `data.alpha`.

Equal client budgets are met from the finite class pools as follows.

1. Draw a multinomial request from each client's profile.
2. When requests exceed a class's supply, sample the requests to retain uniformly without replacement. Randomly interleave the remaining client deficits and sample again using their profiles restricted to available classes.
3. Assign distinct examples from the shuffled class pools. Save both the requested profiles and realized proportions for inspection.

Digits-Five uses domain IDs 0 through 4 for MNIST, MNIST-M, SVHN, USPS and SynthDigits. The same allocation runs independently within each domain over 40 clients. When `samples_per_client` is unset, the training budget is the size of the smallest domain divided by 40, rounded down. This prevents cross-domain borrowing and keeps client budgets equal. Domain IDs are available for evaluating learned memberships. The model receives images and digit targets.

## Held-out splits and inspection

Local evaluation draws disjoint indices from the held-out pool using the same group quotas or Dirichlet profiles in a separate random stream. For shifted clients it uses the updated profiles. Each domain in Digits-Five supplies its own local test points with an equal budget set by the smallest held-out domain. Global balanced accuracy always uses the full test set.

From an installed checkout, the following example generates the small synthetic split without training or downloads.

```python
from fedsoar.config import load_config
from fedsoar.data.datasets import build_datasets
from fedsoar.data.partition import build_local_test_indices, build_partition

cfg = load_config("configs/smoke.yaml")
seed = cfg.experiment.seed
data = build_datasets(cfg.data, seed)
training = build_partition(data.train_targets, cfg.data, seed, data.train_domains)
local = build_local_test_indices(data.test_targets, training, seed, data.test_domains)
print(training.metadata["assigned_samples"], [len(x) for x in local])
```

`training.to_jsonable()` records training indices, group memberships, class profiles, realized histograms and allocation settings. For structured data it also includes the contiguous class blocks and mixing matrix. The index values refer to positions within the corresponding dataset split. Keep the dataset version and ordering fixed when reusing them.
