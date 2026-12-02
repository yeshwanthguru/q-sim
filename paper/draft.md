# When Does a Quantum Planner Pay Off in a Robot Control Loop? A Latency- and Noise-Aware Simulation Study

> DRAFT v0.1. Numbers come from `results/qaoa_sweep.csv`, `results/latency_v2.csv`, `results/latency_v3.csv`.
> Items marked **[TODO]** are missing work or unverified claims. No citations are included yet; do not
> invent any. Fill the Related Work from real sources.

## Abstract

Quantum optimisation is often proposed for robot task planning, but evaluations usually ignore the two
costs a control loop actually pays: hardware noise and call latency. We present an open framework in which
a PyBullet control loop calls a swappable quantum backend (ideal simulator, noise-scaled simulator, or a
real device **[TODO: hardware]**) through one interface, with a latency injector and an asynchronous planner
with a greedy fallback. On a two-robot waypoint-assignment task solved with QAOA, we find that
(i) solution quality degrades smoothly with noise, and QAOA's best-of-shots advantage over random sampling
(significant at 10 to 14 qubits at baseline noise, Holm-corrected) disappears at 2x to 4x baseline noise; (ii) blocking quantum calls make the system slower than having no
planner once latency reaches about 1 s (ratio 1.16 to 1.21 vs. greedy) and about 4x slower at 10 s, while an
asynchronous design tolerates this at the cost of the plan arriving too late to matter at 10 s; and
(iii) QAOA-proposed assignments re-ranked by the true cost beat an equal budget of random proposals, but a
classical sampler matched to QAOA's surrogate-energy distribution performs the same (n = 10), simple classical
neighbourhood search beats noisy QAOA significantly (n = 12), and classical local search on the true cost is
better still and runs in milliseconds. We report the results as negative or conditional, and release code and data.

## 1. Introduction

- Motivation: interest in quantum optimisation for robotics (task allocation, routing). **[TODO: cite]**
- Gap: reported results rarely include noise and, almost never, end-to-end latency inside a real-time loop.
- Research questions
  - **RQ1** How do noise and circuit depth affect QAOA solution quality as problem size grows?
  - **RQ2** What latency budget does a control loop impose, and how do blocking and asynchronous
    integration compare?
  - **RQ3** (open) Does the noisy simulator predict real-device behaviour? **[TODO: needs hardware runs]**
- Contributions
  1. An open simulation framework (backend interface, latency injector, async planner, PyBullet loop).
  2. A controlled study of noise and latency effects with classical baselines and fairness variants.
  3. An honest account of when the quantum planner helps, and when it does not.

## 2. Related Work **[TODO]**

Topics to cover with real references: QAOA and its noise sensitivity; quantum approaches to routing and
task allocation; hybrid quantum-classical workflows and runtime latency; robotics simulators and
software-in-the-loop evaluation; benchmarking quantum optimisation against classical heuristics.

## 3. Framework

- **`QuantumBackend` interface.** Every backend returns measurement counts plus timing metadata.
  Implementations: ideal Aer; noisy Aer with depolarising and readout error scaled by a factor
  (baseline: 1q 3e-4, 2q 1e-2, readout 2%); a `LatencyInjector` wrapper that adds modelled queue and
  per-shot delay. A real-device backend is **[TODO]**.
- **Control loop.** Two velocity-controlled point robots in PyBullet (zero gravity). A virtual clock is used
  so that latencies of seconds can be swept quickly. A plan returned after latency L is applied on the next
  control tick, so the loop rate quantises the effective latency to ceil(L/dt)*dt.
- **Integration modes.** `none` (greedy fallback only), `async` (greedy until the plan arrives, then follow
  it), `sync` (robots wait for the plan).

## 4. Problems and Methods

**Task.** Assign n waypoints to two robots (starts at opposite corners of the unit square) so all
waypoints are visited as soon as possible. Each robot visits its group by nearest-neighbour order.

**Objective A (proxy, used for the noise sweep).** Balanced clustering: minimise within-group distance plus a
balance penalty. This is a native Ising problem (n qubits = n waypoints).

**Objective B (makespan, used for the latency study).** True cost T(x) = longer of the two robots'
nearest-neighbour tour lengths. T is not Ising-form, so QAOA uses a least-squares Ising surrogate
(linear + pairwise terms, rank correlation with T about 0.91 at n = 10).

**QAOA.** |+> start, cost layer RZ/RZZ, RX mixer, depth p in {1, 2}. Angles are tuned on an exact noise-free
NumPy simulation, then the circuit runs on the noisy backend ("train ideal, execute noisy"). The planner
returns the lowest-surrogate-energy sample of 128 shots. A test checks that the backend circuit and the
tuning simulator agree.

**Baselines and variants.** Greedy-only; exact optimum (oracle); classical 1-flip local search with 20
restarts on (a) the true cost and (b) the same surrogate QAOA sees; random sampling with the same shot budget
with and without true-cost re-ranking; QAOA with true-cost re-ranking of its samples.

## 5. Results

### 5.1 Noise and size (RQ1)

Setup: n in {6, 8, 10, 12, 14}, p in {1, 2}, 30 instances per cell, 128 shots (`results/qaoa_sweep30.csv`,
summarised by `experiments/summarize_sweep.py`). AR = approximation ratio, 1 is optimal, 0.5 is random
guessing. Medians with 95% bootstrap CIs. Objective A.

| Backend (n = 14, p = 2) | AR of mean sample | AR of best of 128 |
|---|---|---|
| ideal | 0.853 [0.824, 0.875] | 1.000 [0.989, 1.000] |
| noise x0.5 | 0.823 [0.802, 0.836] | 0.988 [0.967, 0.998] |
| noise x1 | 0.806 [0.781, 0.823] | 0.959 [0.944, 0.978] |
| noise x2 | 0.788 [0.768, 0.797] | 0.939 [0.923, 0.948] |
| noise x4 | 0.783 [0.771, 0.795] | 0.920 [0.902, 0.937] |
| random sampling | 0.500 | 0.931 [0.924, 0.942] |

Findings: quality falls smoothly with noise. Paired Wilcoxon tests of best-of-128 against random sampling
(Holm-corrected within each n): at n = 10, 12 and 14, QAOA is significantly better for noise up to x1 at both
depths (median gain 0.02 to 0.06), while at x2 and x4 the advantage is mostly not significant (n = 10, p = 2
stays significant at x2). At n <= 8 the 128-shot budget covers most of the state space, so all methods
tie. The median probability of sampling the exact optimum is at most 0.03 even for the ideal simulator at
n >= 10, and about 0 under noise. Local search reaches 1.000 at every size.
The first sweep used 1024 shots, where best-of-shots was trivially 1.0 for all methods, so we chose 128 shots
after seeing this. To check that the conclusions are not an artefact of that choice we swept the budget at
n = 12, p = 2, 20 instances (`experiments/shot_sweep.py`, `results/shot_sweep_n12.csv`):

| Shots | random | QAOA ideal | QAOA noise x1 | noise-x1 minus random (Holm p) |
|---|---|---|---|---|
| 32 | 0.909 | 1.000 | 0.963 | +0.042 (0.019) |
| 64 | 0.917 | 1.000 | 0.977 | +0.022 (0.013) |
| 128 | 0.941 | 1.000 | 0.996 | +0.034 (0.002) |
| 256 | 0.947 | 1.000 | 1.000 | +0.042 (0.002) |
| 512 | 0.957 | 1.000 | 1.000 | +0.031 (0.002) |

(median best-of-shots AR). QAOA's advantage over random sampling at baseline noise is significant at every
budget from 32 to 512 shots (all Holm p < 0.05), so the 128-shot choice does not drive the result. Note that
this only compares QAOA to random sampling, which is a weak baseline; the stronger classical comparisons are in 5.3.

### 5.2 Latency and integration mode (RQ2)

Setup: n = 10, 40 instances, loop rates 10, 50, 100 Hz, injected latency 0 to 10 s. Ratio = makespan /
greedy-only makespan (below 1 is better); 95% bootstrap CI of the median. Objective B, 50 Hz shown.

| Method | Latency | Ratio | 95% CI |
|---|---|---|---|
| oracle optimum | 0 | 0.76 | [0.71, 0.89] |
| QAOA async | 10 ms | 0.87 | [0.81, 0.98] |
| QAOA async | 1 s | 0.89 | [0.82, 0.96] |
| QAOA async | 10 s | 1.00 | plan never used |
| QAOA sync | 10 ms | 0.88 | [0.82, 0.98] |
| QAOA sync | 1 s | 1.16 | [1.10, 1.32] |
| QAOA sync | 10 s | 4.01 | [3.73, 4.47] |

Multiple-comparison correction (`experiments/holm_corrections.py`; Holm over all 57 method/rate/latency
comparisons against greedy-only) changes the picture for the surrogate-pick planner: QAOA async is **not**
significantly better than greedy at any latency (Holm p >= 0.51 at 50 Hz), so the apparent 11 to 13% gain is not
established. What survives correction: blocking QAOA at 1 s and 10 s is significantly worse than greedy
(Holm p < 0.0001); classical search on the true cost is significantly better (Holm p = 0.0002), as is
classical search on the surrogate (p = 0.048); and QAOA with true-cost re-ranking in async mode is
significantly better for latencies up to 0.1 s (Holm p <= 0.002) but not at 1 s (p = 0.10).

Findings: blocking calls become harmful at about 1 s and are about 4x slower at 10 s. Asynchronous use
protects the loop but the plan is useless once latency exceeds the task duration (about 3.5 s here). The loop
rate matters: at 10 Hz a 10 ms call costs a full 100 ms tick. **[TODO: the injected latencies are assumed;
replace or supplement with measured queue and execution times from real devices.]**

### 5.3 Fairness variants

Planner quality is the true cost relative to the best possible (1.000 is optimal), n = 10, 40 instances.

| Planner | Cost ratio | 50 Hz loop ratio (async/sync, low latency) |
|---|---|---|
| random assignment | 1.627 | n/a |
| classical, true cost | 1.000 | 0.77 |
| classical, surrogate only | 1.091 | 0.88 |
| QAOA, lowest surrogate energy | 1.128 | 0.87 |
| random 128 + true-cost re-rank | 1.142 | 0.88 |
| QAOA + true-cost re-rank | 1.000 | 0.80 |

Findings: with only the surrogate, classical search and QAOA perform alike. QAOA samples re-ranked by the
true cost beat an equal budget of random samples. To test the source of that benefit we ran classical
proposers with the same true-cost re-ranking (`experiments/classical_rerank.py`, 40 instances per size, mean
ratio to optimum):

| Proposer (+ true-cost re-rank) | n = 10 mean (P(opt)) | n = 12 mean (P(opt)) | n = 14 mean (P(opt)) |
|---|---|---|---|
| random 128 | 1.150 (0.12) | 1.187 (0.03) | 1.222 (0.00) |
| bit-flip neighbourhood of surrogate optimum | 1.066 (0.38) | 1.053 (0.40) | 1.087 (0.20) |
| all states within Hamming distance 2 of surrogate optimum | 1.059 (0.42) | 1.049 (0.45) | 1.079 (0.30) |
| Boltzmann sampler matched to QAOA's mean surrogate energy | 1.048 (0.47) | 1.101 (0.28) | 1.155 (0.05) |
| QAOA, ideal simulator | 1.028 (0.70) | 1.044 (0.47) | 1.096 (0.20) |
| **QAOA, noise x1** | **1.044 (0.53)** | **1.094 (0.23)** | **1.163 (0.03)** |
| classical local search on true cost (no re-rank) | 1.035 (0.68) | 1.025 (0.70) | 1.047 (0.45) |

Paired Wilcoxon tests against noisy QAOA, Holm-corrected over the six comparison methods within each n
(`experiments/holm_corrections.py`):

- n = 10: noisy QAOA is statistically indistinguishable from every classical method except random sampling
  (Holm p >= 0.54), which it beats (p = 0.0001).
- n = 12: the neighbourhood heuristics (Holm p = 0.017 to 0.022), classical local search (p = 0.0002) and ideal
  QAOA (p = 0.012) are all significantly better than noisy QAOA; the matched Boltzmann sampler ties it.
- n = 14: all neighbourhood heuristics, local search and ideal QAOA are significantly better than noisy QAOA
  (Holm p <= 0.0002); the matched Boltzmann sampler ties it (p = 0.48). Noisy QAOA's mean ratio (1.163) is
  close to the random-128 baseline (1.222) and has an optimal-hit rate of 3%.

We therefore find no evidence that QAOA adds anything beyond concentrating samples near the surrogate optimum,
which classical samplers do at no quantum cost, and the gap in favour of classical methods grows with n as noise
degrades the circuit. Ideal QAOA is competitive with the cheap neighbourhood heuristics but not better.
(Medians for QAOA are 1.000 at n = 10 but the mean is the more informative statistic here.)

### 5.4 Noise-aware angle tuning

A natural objection is that the ideal-vs-noisy gap comes from tuning the angles noise-free. We refined the
angles directly on the noisy backend (`experiments/noise_aware_tuning.py`): warm start from the noise-free
angles, then 60 COBYLA evaluations of the sampled mean energy on the noise x1 backend (256 shots, fixed
seed), and compared both angle sets on fresh seeds (5 repeats x 128 shots), objective A, p = 2,
20 instances per size, paired Wilcoxon.

| n | metric | ideal-tuned angles | noise-tuned angles | mean diff | p |
|---|---|---|---|---|---|
| 12 | mean-sample AR | 0.798 | 0.798 | -0.0003 | 0.78 |
| 12 | best-of-128 AR | 0.981 | 0.979 | -0.0013 | 0.35 |
| 14 | mean-sample AR | 0.790 | 0.790 | +0.0008 | 0.43 |
| 14 | best-of-128 AR | 0.963 | 0.966 | +0.0031 | 0.59 |

Noise-aware tuning recovers none of the gap at either size, so the degradation is not a tuning artefact within
this budget. This does not rule out better tuning methods (more evaluations, noise-aware ansatz or error
mitigation), which we leave open.

## 6. Discussion and Limitations

- No evidence of quantum advantage; results are conditional and mostly negative for blocking use.
- Scale: 6 to 14 qubits (at n = 10 the state space has 1024 elements and can be enumerated).
- Noise model is generic and uncalibrated to a device. Angles are tuned noise-free; a limited noise-aware
  refinement (60 evaluations) made no difference, but stronger tuning or error mitigation was not tested.
- One scenario (2 robots, short task); latencies assumed. Holm correction was applied in all three studies;
  the shot sweep covers n = 12 only.
- The surrogate quality limits QAOA; non-Ising costs may need deeper encodings.
- Real-device results (RQ3) are not yet available.

## 7. Conclusion

A quantum planner can be integrated safely only asynchronously with a fallback, and only helps when its
latency is well under the task duration. In our setting the benefit is small, conditional on re-ranking with
a classical cost evaluator, and matched or beaten by simple classical samplers and local search. The framework makes these trade-offs measurable
for other simulators and backends.

## Reproducibility

Code: `quantum_poc/`, `experiments/`. Commands: `python experiments/qaoa_sweep.py 10 6,8,10,12,14
results/qaoa_sweep.csv 128` and `python experiments/latency_study.py 40 10 results/latency_v3.csv`.
Seeds are fixed per instance. Environment: WSL2 Ubuntu, Python 3.14, Qiskit 2.6.2, Qiskit Aer 0.18.4,
PyBullet. Exact versions are pinned in `requirements.txt`. **[TODO: tag the final code release.]**

## Remaining work before submission

1. Real-hardware runs and measured latencies (needs your IBM Quantum token).
2. Related work with real citations.
3. Second scenario or a larger task so latency conclusions are not tied to a 3.5 s episode.
4. Figures: architecture diagram, AR vs noise by depth, latency vs ratio by mode, planner-quality bars.
5. Optional: stronger noise mitigation or tuning than the 60-evaluation refinement in 5.4.
6. Tag a release of the final code, then post to arXiv and submit to a workshop.

Done: noise sweep with CIs and Holm correction, shot-budget sweep, classical re-rank comparison at n = 10, 12
and 14, Holm correction of the latency study, noise-aware tuning, repository with pinned requirements.
