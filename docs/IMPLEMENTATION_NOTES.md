# FedSOAR implementation notes

The [benchmark configuration](../configs/cifar100.yaml) supplies the defaults below. The [smoke configuration](../configs/smoke.yaml) reduces the model and workload for testing.

## One communication round

The server first collects a summary from every client and sets all $K$ entries in each membership row to $1/K$. Each round samples 20 of 200 active clients uniformly without replacement. Participants compute summaries with the **round-start global model** and train independent copies of that model. The server updates their cache entries. Other clients retain their latest summaries, which may come from older feature extractors.

Refreshes use the zero-based round index. CSV round numbers begin at one. At index zero, all three refreshes run in the order below. A 300-round run therefore includes 60 weight updates, 30 embedding refreshes and 15 mixture fits. The server aggregates updates in every round.

| Interval | Operation | Main settings |
|---|---|---|
| 5 rounds | Update the dual-scale weight | Initial weight 0.5, step size 0.05, regularization 0.01 |
| 10 rounds | Rebuild the graph and train the VGAE | 20 neighbors, temperature 0.5, hidden width 64, latent width 16, 50 Adam epochs at 0.01 |
| 20 rounds | Fit the Gaussian mixture | 5 full-covariance components, five k-means initializations, covariance regularization 1e-6, at most 100 EM iterations per fit |

## From summaries to memberships

Each summary contains a label histogram with one pseudocount per class and the mean of 256 random Fourier features of the penultimate activations. Clients share a Gaussian projection and uniform phases seeded with the run seed plus 101. The Gaussian kernel uses `rff_gamma=1`. The benchmark uses all local samples and leaves the feature vectors unnormalized.

The server computes Jensen–Shannon divergence between histograms and squared Euclidean distance between Fourier means. It divides each discrepancy matrix by its own largest off-diagonal value plus 1e-12. Let $m$ be the mean calibrated divergence minus the mean calibrated squared distance over unordered, distinct pairs. Each refresh takes **one** projected step.

$$
\omega \gets \mathrm{clip}_{[0,1]}\!\left(
\omega - \eta_\omega [m - \rho(1-2\omega)]
\right).
$$

The server combines calibrated JSD and squared MMD with weights $\omega$ and $1-\omega$. For mixed discrepancy $H_{ij}$, the edge weight is $\exp(-H_{ij}/\tau_h)$. The graph takes the union of directed top-k neighbor lists. The graph diagonal is zero. The encoder adds self-loops for degree-normalized message passing. The decoder uses binary edge presence off the diagonal. The loss divides both the reconstruction sum and the Gaussian KL sum by the client count. The encoder and Adam state persist across refreshes. The mixture model fits the posterior means.

## Population shares and participating updates

Let $\Gamma$ contain the latest memberships of **all** active clients, and let $S$ be the current participants. The server computes one coefficient per participating client before accumulating the model tensors.

$$
\pi_k=\frac{1}{N}\sum_{j=1}^N\Gamma_{jk},\qquad
w_i=\sum_k \pi_k\frac{\Gamma_{ik}}{\sum_{j\in S}\Gamma_{jk}+\varepsilon},\qquad
\theta_g\gets\theta_g+\eta_g\sum_{i\in S}w_i\Delta\theta_i .
$$

The default server step is 1 and the stabilizer is 1e-12. A cluster with no participating mass contributes zero. The code preserves the resulting attenuation without rescaling the remaining weights. At full participation with zero stabilizer and positive cluster masses, every coefficient equals $1/N$.

With `sample_weighted_updates=true`, the server uses sample-count-weighted population shares and multiplies participating memberships by local sample counts in both numerator and denominator. Partial participation then requires counts for the whole population. Floating-point updates include batch-normalization statistics. Integer counters keep their server values.

## Reading diagnostics

- `round_times.csv` records every round. On weight updates, `mean_difference` and `omega_gradient` describe the step, while `omega` and `omega_objective` describe the result. Empty refresh-only fields indicate skipped operations.
- `metrics.csv` records evaluation rounds. Inspect `mixture_priors` together with `participants` to distinguish population shares from the sampled clients. The within-cluster sum of squares (`wss`) persists until the next mixture fit.
- `summary.json` summarizes the balanced-accuracy curve and final local accuracy. Digits-Five runs also report agreement between the largest membership per client and the recorded domain using ARI and NMI.
