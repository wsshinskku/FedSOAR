# FedSOAR implementation notes

The [benchmark configuration](../configs/cifar100.yaml) supplies the defaults below. The [smoke configuration](../configs/smoke.yaml) reduces the model and workload for testing.

## One communication round

The server first collects a summary from every client and sets all $K$ entries in each membership row to $1/K$. Each round samples 20 of 200 active clients uniformly without replacement. Participants compute summaries with the **round-start global model** and train independent copies of that model. The server updates their cache entries. Other clients retain their latest summaries, which may come from older feature extractors.

Refreshes use the zero-based round index. CSV round numbers begin at one. All three schedules start at index zero. FedSOAR executes the due operations in the order below. A 300-round run includes 30 embedding refreshes, 15 mixture fits, 300 aggregations and 60 opportunities to update the weight.

| Interval | Operation | Main settings |
|---|---|---|
| 10 rounds | Rebuild the graph and train the VGAE | 20 neighbors, temperature 0.5, hidden width 64, latent width 16, 50 Adam epochs at 0.01 |
| 20 rounds | Fit the Gaussian mixture | 5 full-covariance components, five k-means initializations, covariance regularization 1e-6, at most 100 EM iterations per fit |
| 1 round | Aggregate model updates | Latest cached memberships and population shares |
| 5 rounds | Fit the weight for future graphs | Initial weight 0.5, step size 0.05, regularization 0.01 |

At index 0 the graph uses 0.5. The fits at indices 0 and 5 update the same scalar in sequence, so the graph at index 10 uses the result from index 5. Memberships remain cached until the next mixture fit.

## From summaries to memberships

Each summary contains a label histogram with one pseudocount per class and the mean of 256 random Fourier features of the penultimate activations. Clients share a Gaussian projection and uniform phases seeded with the run seed plus 101. The Gaussian kernel uses `rff_gamma=1`. The benchmark uses all local samples and leaves the feature vectors unnormalized.

The server computes Jensen–Shannon divergence between histograms and squared Euclidean distance between Fourier means. It divides each discrepancy matrix by its own largest off-diagonal value plus 1e-12.

The server combines calibrated JSD and squared MMD with weights $\omega$ and $1-\omega$. For mixed discrepancy $H_{ij}$, the edge weight is $\exp(-H_{ij}/\tau_h)$. The graph takes the union of directed top-k neighbor lists. The graph diagonal is zero. The encoder adds self-loops for degree-normalized message passing. The decoder uses binary edge presence off the diagonal. The loss divides both the reconstruction sum and the Gaussian KL sum by the client count. The encoder and Adam state persist across refreshes. The mixture model fits the posterior means.

## Learning the relation weight

At each scheduled fit the server recalibrates the discrepancies over the full summary cache. For participants $i,j$, write $a_{ij}$ and $b_{ij}$ for their calibrated JSD and squared MMD, $x_{ij}=a_{ij}-b_{ij}$ and $H_{ij}(w)=b_{ij}+w x_{ij}$. The target measures dissimilarity of the existing model deltas.

$$
y_{ij}=\frac{1-\cos(\Delta\theta_i,\Delta\theta_j)}{2},\qquad
L(w)=\operatorname{mean}_{(i,j)\in P_t}\left(H_{ij}(w)-y_{ij}\right)^2+\rho(w-0.5)^2 .
$$

$P_t$ contains unordered distinct pairs from this round with finite, nonzero norms and finite dot products. With 20 participants there are at most 190 such pairs. An empty set leaves the weight unchanged. The server accumulates a Gram matrix across floating-point delta tensors, including batch-normalization statistics, without uploading extra fields. For $M$ participants and $d$ floating coordinates, this costs $O(M^2d)$ server work per fit.

After aggregation, the server makes one projected gradient step.

$$
w_{t+1}=\operatorname{clip}_{[0,1]}\left(w_t-\eta_\omega\left[2\operatorname{mean}_{P_t}\big(x_{ij}(H_{ij}(w_t)-y_{ij})\big)+2\rho(w_t-0.5)\right]\right).
$$

On other rounds the scalar is unchanged. The penalty encourages equal weights but still permits endpoints. Fitting update directions alone does not guarantee improved accuracy. The legacy `adaptive` configuration uses the mean of $x_{ij}$ over all client pairs plus the penalty gradient and updates before graph construction.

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

- `round_times.csv` records every round. In FedSOAR runs `graph_omega` is the weight used for each rebuilt graph, while `omega` is the end-of-round scalar saved for future use. `omega_pairs` is blank between fits and zero on skipped fits. `omega_mse_before` is the unpenalized prediction error before fitting on the current pairs. `omega_gradient` gives the full gradient, `omega_objective` the penalized loss after projection, and `omega_at_boundary` flags fitted endpoints. For continuity, `mean_difference` records the population mean of $a_{ij}-b_{ij}$ at each scheduled fit. This statistic is descriptive and does not enter the squared-error gradient.
- `metrics.csv` records evaluation rounds. Inspect `mixture_priors` together with `participants` to distinguish population shares from the sampled clients. The within-cluster sum of squares (`wss`) persists until the next mixture fit.
- `summary.json` summarizes the balanced-accuracy curve and final local accuracy. Digits-Five runs also report agreement between the largest membership per client and the recorded domain using ARI and NMI.
