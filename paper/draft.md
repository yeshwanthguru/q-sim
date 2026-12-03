# When Does a Quantum Planner Pay Off in a Robot Control Loop? A Latency- and Noise-Aware Simulation Study

> **SUPERSEDED: the maintained paper is `paper/arxiv/main.tex` (compiled `main.pdf`); this Markdown draft is kept
> only as an earlier working copy and may be out of date.**
> DRAFT v0.4. Numbers come from the CSV files in `results/`; figures are produced by `experiments/make_figures.py`.
> Items marked **[TODO]** are missing work. Related-work statements were checked against the cited pages
> (see the verification note in Section 2); several full texts were unreadable and are flagged there.
> Real hardware was used only for a small validation (Section 5.9: 15 jobs on one IBM device); everything else is simulation.

## Abstract

Quantum optimisation is often proposed for robot task planning, but evaluations usually ignore the two
costs a control loop actually pays: hardware noise and call latency. We present an open framework in which
a PyBullet control loop calls a swappable quantum backend (ideal simulator, noise-scaled simulator, or a
calibration-snapshot device model, or an IBM Quantum device) through one interface, with a latency injector
and an asynchronous planner with a greedy fallback. Almost all experiments are simulations; a small hardware
validation (15 jobs on one device) measured round-trip times and sample quality. On a two-robot waypoint-assignment task solved with QAOA,
we find that (i) solution quality degrades smoothly with noise, and QAOA's best-of-shots advantage over random
sampling (significant at 12 and 14 qubits at baseline noise, Holm-corrected, and not reliably at 10) mostly
disappears at 2x to 4x baseline noise and is significant in only 1 of 15 size-by-device comparisons across five
calibration-snapshot device models with routing; zero-noise extrapolation recovers 43 to 76% of the
expected-energy gap in simulation but cannot improve best-of-shots;
(ii) blocking quantum calls make the system slower than having no planner once latency reaches about 1 s
(ratio 1.16 to 1.21 vs. greedy) and about 4x slower at 10 s, while an asynchronous design with a greedy
fallback protects the loop but the plan arrives too late to matter at 10 s on a 3.5 s task; with lookahead on a
longer task stream, latency is hidden when it is shorter than the lookahead window (about 1 s with one batch,
more with deeper lookahead and a parallel QPU queue), but with a serial queue no lookahead helps once the
service time exceeds the task duration (measured between 2 s and 3.5 s for 3.5 s tasks); on the IBM device we
measured a median round trip of 10 s (5 to 28 s) for a single 128-shot job, longer than the blocking threshold,
and QAOA's best-of-128 beat random sampling in 11 of 15 jobs (pooled p = 0.035, uncorrected); and (iii) QAOA-proposed assignments re-ranked by the true cost beat an
equal budget of random proposals, but a classical sampler matched to QAOA's surrogate-energy distribution
performs the same (n = 10), simple classical neighbourhood search beats noisy QAOA significantly (n = 12 and 14),
and classical local search on the true cost is better still and runs in milliseconds. We report the results as
negative or conditional, and release code and data.

## 1. Introduction

- Motivation: interest in quantum optimisation for robotics (task allocation, routing); see Section 2.
- Gap: to our knowledge, and based on a limited literature search, existing studies treat quantum planning
  offline or study quantum policies in the inner control loop; we found no measured comparison of how a
  quantum *planner* should be integrated into a robot control loop (blocking, asynchronous, lookahead).
- Research questions
  - **RQ1** How do noise and circuit depth affect QAOA solution quality as problem size grows?
  - **RQ2** What latency budget does a control loop impose, and how do blocking and asynchronous
    integration compare?
  - **RQ3** Is the conclusion robust to a calibration-snapshot device model with routing, and does a small
    real-hardware validation agree with it?
- Contributions
  1. An open simulation framework (backend interface, latency injector, async planner, PyBullet loop).
  2. A controlled study of noise and latency effects with classical baselines and fairness variants.
  3. An honest account of when the quantum planner helps, and when it does not.

## 2. Related Work

*Verification note (2026-12-03): each statement below was checked against the cited page by reading the
abstract and as much body text as was retrievable (arXiv HTML or abstract pages; some pages were truncated and
the remainder was seen only through machine summaries, flagged "per summary"). The Research Square preprint
(a second search attempt returned nothing) and the lablab.ai page could not be read and are not relied on.
Full-paper checks are still needed for the items marked **[TODO]**, and ICRA/IROS/IEEE Quantum Week proceedings have not been searched directly.*

**Quantum planning for robots.** Schuetz et al. study robot trajectory planning with a classical biased
random-key genetic algorithm and, as a standalone comparison, a QUBO solved with QBSolv on annealing hardware
([arXiv 2206.03651](https://arxiv.org/abs/2206.03651), Phys. Rev. Applied 2022). Per summary, the annealing
route is about on par with a greedy baseline at much longer run times, does not scale beyond about 30 seams,
and embedding overhead means industrial-scale instances would need far more qubits than available hardware
provides. qRobot is a hybrid CPU/QPU proof of concept for mobile-robot order picking and batching in
warehouses, with no classical baseline ([arXiv 2105.04865](https://arxiv.org/abs/2105.04865)). A 2026 preprint
(Bang et al., [arXiv 2606.14252](https://arxiv.org/abs/2606.14252)) applies CVaR-QAOA to multi-drone zone
assignment, with an LLM front-end that turns natural-language instructions into constraints and a graph
partitioner that splits the QUBO under a qubit budget. It runs on a noiseless Qiskit Aer statevector simulator
(physical hardware is left to future work), compares only against exhaustive search, reports 289 of 300
instances at the global optimum, and has no robot simulator, loop rate or queue-time model (read from the arXiv
HTML version; the PDF text and the plotted runtime values were not readable). A 2026 Springer chapter benchmarks QAOA for capacity-constrained multi-robot task allocation on a
16-qubit instance derived from a Solomon VRPTW instance
([DOI 10.1007/978-3-032-42348-1_2](https://doi.org/10.1007/978-3-032-42348-1_2); title and search snippet only,
the full text is behind a login **[TODO: obtain and read; check overlap with our QAOA task]**). These address
offline or batch planning rather than closed-loop timing.

**Quantum latency in control loops.** A study of simulated variational quantum policies for cart-pole control
reports about 3 s per quantum step on a cloud QPU (over 3.7 s per action) and concludes cloud hardware is
infeasible for closed-loop control, with a target below 15 ms
([arXiv 2508.01690](https://arxiv.org/abs/2508.01690), verified in the HTML text: QPU step 3000 ms, cloud
delay 700 ms, over 3.7 s per action). A separate 2026 study runs a hybrid actor-critic cart-pole policy on a
5-qubit superconducting QPU and varies the shot count (128 to 1024); per summary, control frequency was
studied in emulation rather than on hardware
([arXiv 2605.01716](https://arxiv.org/abs/2605.01716)). Both concern quantum policies in the inner loop; we
study a quantum *planner* in the outer loop and compare integration modes.

**Hybrid workflows and queue latency.** Qurator reports that a circuit executing in about 3 s can wait minutes
to a day in a queue and cuts queue time by 30 to 75% at high load with queue-aware scheduling, evaluated on a
simulator driven by four months of real queue data
([arXiv 2604.05505](https://arxiv.org/abs/2604.05505)). Qonductor (SC '25) is a cloud orchestrator evaluated
with Qiskit fake backends patched to keep their own queues
([arXiv 2408.04312](https://arxiv.org/abs/2408.04312)). HybridQC is a hardware-grounded simulator whose target
is physical QPU occupancy, with a host-to-QPU link model and an optional cloud queue/orchestration proxy
([arXiv 2607.13352](https://arxiv.org/html/2607.13352)). None of the three couples its model to a robot, plant
or control-loop simulator (checked in the text read). Closest in spirit to our asynchronous and lookahead
designs, EFaaS (arXiv preprint, 2026) proposes a non-blocking dispatch handle for hybrid variational loops so
that result-independent classical work (for example transpiling the next circuit) overlaps the QPU call; it
explicitly does not speculate on the optimiser step, which depends on the pending measurement
([arXiv 2605.27540](https://arxiv.org/abs/2605.27540)). Per summary of the parts not read verbatim, it is
evaluated in a discrete-event simulation with assumed lognormal queue times and involves no robotics or
real-time deadlines. Our setting differs: the overlapped work is the robot's own execution of earlier tasks,
and the quantity measured is task completion time under blocking, asynchronous and lookahead integration.

**Design guidance.** A web chapter on quantum computing for robotics (not peer reviewed, no cited
measurements) recommends applying quantum computation to selected optimisation windows when enough time is
available, keeping classical scheduling for urgent replanning when quantum latency exceeds deadlines, and
setting deadlines that reject late quantum results with a fallback
([DEV Community chapter](https://dev.to/richard_minsoogo/future-ai-native-robotics-ch11-quantum-computing-for-robotics-en-5c6a);
the deadline/fallback passage was checked in its Korean text). Our experiments quantify this advice.

**QAOA versus classical heuristics.** Benchmarks on related problems find classical methods matching or
beating quantum or quantum-inspired ones: for layered software-architecture recovery, monolithic QAOA reaches
the optimum in 6.7% of runs on the largest instance and is "competitive with but does not outperform" Tabu
search, with decomposition raising the rate to 93.3% (preprint,
[arXiv 2611.09744](https://arxiv.org/abs/2611.09744)); for HPC workflow scheduling, quantum-inspired QUBO
methods (classical annealing, not quantum hardware) are matched or beaten on makespan by the HEFT heuristic and
a CP-SAT solver (accepted at ISC26, [arXiv 2605.25350](https://arxiv.org/abs/2605.25350)); and in the QUARK
application benchmark (IEEE QCE 2022, [arXiv 2202.03028](https://arxiv.org/abs/2202.03028)), per summary,
quantum annealing beat random and reverse-greedy baselines on a robot-path problem but not simulated
annealing, and greedy gave the shortest TSP paths on average. A Research Square preprint on human-robot task
allocation reports a similar pattern in its title and abstract only, and its full text could not be read
**[TODO: verify before citing]**. Our classical-comparison results are consistent with this body of work and are
not claimed as novel.

**Simulators.** A web search surfaced a hackathon page for a PyBullet plus Qiskit-noise "quantum-enhanced
robotics simulator"; the page now redirects elsewhere, no paper or repository was found, and its claims are
unverified, so we do not rely on it. **[TODO: search proceedings and GitHub for similar frameworks.]**

## 3. Framework

- **`QuantumBackend` interface.** Every backend returns measurement counts plus timing metadata.
  Implementations: ideal Aer; noisy Aer with depolarising and readout error scaled by a factor
  (baseline: 1q 3e-4, 2q 1e-2, readout 2%); a `LatencyInjector` wrapper that adds modelled queue and
  per-shot delay; and an offline device model (`FakeDeviceBackend`) that routes circuits onto an IBM
  device's coupling map and simulates that calibration snapshot's noise (no account or network access).
  An `IBMRuntimeBackend`-style path (`quantum_poc/ibm_backend.py`) submits jobs to IBM Quantum asynchronously
  with a hard QPU-time budget and later collects queue, execution and usage times (used in Section 5.9).
- **Control loop.** Two velocity-controlled point robots in PyBullet (zero gravity). A virtual clock is used
  so that latencies of seconds can be swept quickly. A plan returned after latency L is applied on the next
  control tick, so the loop rate quantises the effective latency to ceil(L/dt)*dt.
- **Integration modes.** `none` (greedy fallback only), `async` (greedy until the plan arrives, then follow
  it), `sync` (robots wait for the plan).

![Framework architecture](../figures/fig1_architecture.png)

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

![Approximation ratio versus noise](../figures/fig2_ar_vs_noise.png)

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
tie. The median probability of sampling the exact optimum is about 0.03 at most, even for the ideal simulator at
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
budget from 32 to 512 shots at n = 12 (all Holm p < 0.05), so the 128-shot choice does not drive the result
there. We repeated the sweep at the other two sizes (`results/shot_sweep_n10.csv`, `results/shot_sweep_n14.csv`,
20 instances each, same protocol, noise-x1 minus random as median difference with Holm p over the 10 tests of each
size):

| Shots | n = 10 random / QAOA x1 | n = 10 diff (Holm p) | n = 14 random / QAOA x1 | n = 14 diff (Holm p) |
|---|---|---|---|---|
| 32 | 0.962 / 0.980 | -0.001 (0.40) | 0.865 / 0.935 | +0.062 (0.001) |
| 64 | 0.969 / 0.982 | +0.005 (0.39) | 0.907 / 0.956 | +0.051 (0.001) |
| 128 | 0.985 / 1.000 | +0.001 (0.21) | 0.922 / 0.968 | +0.035 (0.001) |
| 256 | 1.000 / 1.000 | 0.000 (0.21) | 0.941 / 0.982 | +0.034 (0.001) |
| 512 | 1.000 / 1.000 | 0.000 (0.26) | 0.959 / 0.995 | +0.028 (0.001) |

At n = 14 the advantage is significant at every budget. At n = 10 it is not significant at any budget in this
20-instance replication: 128 shots already cover an eighth of the 1024-state space, so random sampling is
near-optimal and there is little room to improve. The 30-instance sweep above found a significant n = 10 effect,
so the n = 10 advantage is small and sensitive to the instance set; we do not claim it. Note that all of this
compares QAOA to random sampling, a weak baseline; the stronger classical comparisons are in 5.3.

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
rate matters: at 10 Hz a 10 ms call costs a full 100 ms tick. The injected latencies are assumed values, not
measurements from real devices; Section 5.9 reports one measured sample.

### 5.3 Fairness variants

Planner quality is the true cost relative to the best possible (1.000 is optimal), n = 10, 40 instances
(the same instances as 5.2; values in this first table are **medians**). The second table below uses a
different, larger instance set and reports **means**, so its numbers differ slightly (for example random + re-rank
1.142 here as a median against 1.150 there as a mean).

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

![Planner quality](../figures/fig4_planner_quality.png)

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
this budget. This does not rule out better tuning methods (more evaluations or a noise-aware ansatz), which we
leave open; error mitigation is tested separately in 5.8, where it does recover part of the expected-energy gap.

### 5.5 Long-task stream with lookahead (RQ2, second scenario)

The single-task study (5.2) lasts only about 3.5 s, so any latency of that order is fatal. To test the case
where latency can be hidden, we ran a stream of 8 waypoint batches (n = 10 each, about 3.5 s per batch under
the greedy fallback, 20 streams, 50 Hz; `experiments/stream_study.py`, `results/stream.csv`). Batch k+1 is
announced when batch k starts, so its plan request is sent then, and only the remaining latency
max(0, L - duration of batch k) delays it. Ratio = total time / greedy-only total; Holm over 20 tests.

| Method | Latency | Ratio | 95% CI | Holm verdict |
|---|---|---|---|---|
| oracle optimum | 0 | 0.752 | [0.728, 0.784] | better |
| classical (sync) | ~1 ms | 0.770 | [0.753, 0.823] | better |
| QAOA async | 0.1 s | 0.869 | [0.847, 0.896] | better |
| QAOA async | 1 s | 0.881 | [0.848, 0.895] | better |
| QAOA async | 5 s | 0.966 | [0.938, 0.996] | n.s. (p = 0.097) |
| QAOA async | >= 10 s | 1.000 | | n.s. |
| QAOA async + true-cost re-rank | 0.1 s / 1 s | 0.785 / 0.791 | [0.760, 0.813] | better |
| QAOA async + true-cost re-rank | 5 s | 0.948 | [0.923, 1.029] | n.s. |
| QAOA sync | 0.1 s / 1 s | 0.871 / 0.907 | [0.850, 0.934] | better |
| QAOA sync | 5 s | 1.343 | [1.325, 1.369] | worse |
| QAOA sync | 10 / 30 / 60 s | 2.13 / 5.24 / 9.91 | | worse |

Findings: with one batch of lookahead, latency up to about 1 s is almost completely hidden and QAOA
(surrogate pick) is significantly better than greedy, which the single-task study could not show. The benefit
disappears once latency approaches or exceeds one batch duration (5 s: not significant; 10 s or more: none),
because a one-batch lookahead cannot hide more than one batch of delay (deeper lookahead is studied in 5.7).
Blocking calls become harmful above about 5 s, and the penalty grows linearly
with latency. Blocking at 0.1 s to 1 s looks beneficial here only because the latency is paid once, for the
first batch, and hidden afterwards. Classical search remains better than QAOA at every latency.
Limitation: robots restart from the corner positions for each batch.

![Latency versus ratio](../figures/fig3_latency_vs_ratio.png)

### 5.6 Calibration-snapshot device model (RQ3)

To check robustness to realistic noise and connectivity we ran the QAOA circuits on a device model built
from the calibration snapshot of an IBM 127-qubit backend shipped with qiskit-ibm-runtime
(`FakeDeviceBackend`, routed onto the heavy-hex coupling map; offline, no hardware; objective A, p = 2,
128 shots, 20 instances; `experiments/device_noise.py`, `results/device_noise.csv`). Medians:

| n | backend | mean-sample AR | best-of-128 AR | 2-qubit gates |
|---|---|---|---|---|
| 10 | generic noise x1 | 0.806 | 1.000 | n/a |
| 10 | device model | 0.799 | 1.000 | 417 |
| 12 | generic noise x1 | 0.800 | 0.996 | n/a |
| 12 | device model | 0.780 | 0.961 | 626 |
| 14 | generic noise x1 | 0.791 | 0.968 | n/a |
| 14 | device model | 0.784 | 0.947 | 872 |

Routing makes circuits about 7 to 8 times deeper (depth 668 to 1016 against 95 to 131 for the all-to-all
generic model). The device model is significantly worse than the generic x1 model in mean-sample quality (mean
difference -0.009 to -0.023, Holm p <= 0.007). Against random sampling, best-of-128 on the device model is
not significantly better at any size after Holm correction (n = 10: p = 0.056; n = 12, 14: p >= 0.18), while
the generic x1 model was significant. The generic noise model is therefore, if anything, optimistic; the
conclusion that QAOA's advantage over even random sampling is fragile under realistic noise holds.
To check that this is not specific to one chip, we ran the same circuits on five offline snapshots of IBM
127-qubit backends (Sherbrooke, Brisbane, Kyoto, Osaka, Cusco; `experiments/device_multi.py`,
`results/device_multi.csv`, 20 instances, 128 shots, Holm over the 15 size-by-device comparisons against
random sampling). Median best-of-128 AR (random in brackets: n = 10 0.985, n = 12 0.941, n = 14 0.922):

| Backend | n = 10 | n = 12 | n = 14 |
|---|---|---|---|
| Sherbrooke | 1.000 | 0.961 | 0.947 |
| Brisbane | 1.000 | 0.967 | 0.945 |
| Osaka | 0.996 | 0.946 | 0.929 |
| Kyoto | 0.979 | 0.936 | 0.928 |
| Cusco | 0.967 | 0.932 | 0.925 |

Only one of the 15 comparisons is significant (Brisbane at n = 12, mean gain +0.030, Holm p = 0.047); Kyoto and
Cusco are not distinguishable from random sampling and sometimes fall below it. All five give the same
circuit sizes after routing (417, 626 and 872 two-qubit gates), so the differences are due to the snapshots'
error rates, not to routing. The fragility of QAOA's advantage over random sampling is therefore not a property
of one snapshot, and its size depends on which device's calibration is used.
Limitations: five snapshots of one device family, no pulse-level runs; error mitigation is studied separately in 5.8.

### 5.7 Lookahead depth and QPU queue model (RQ2)

The stream study (5.5) used one batch of lookahead. We varied the lookahead depth D in {1, 2, 4, 8, 16}
batches and the latency in {5, 10, 30, 60} s, under two QPU service models (`experiments/lookahead_study.py`,
`results/lookahead.csv`; 12 streams of 16 batches, n = 10, 50 Hz, batch duration about 3.5 s, Holm over 80
comparisons against greedy-only). In the *parallel* model every plan request takes L regardless of other
requests; in the *serial* model the QPU serves one request at a time (ready_k = max(request_k, ready_{k-1}) + L).
Plan k is requested when batch k - D starts. Median ratio to greedy-only (lower is better; * = significantly
better, ! = significantly worse after Holm):

| Parallel queue, async | D = 1 | D = 2 | D = 4 | D = 8 | D = 16 |
|---|---|---|---|---|---|
| L = 5 s | 0.998 | 0.928* | 0.928* | 0.928* | 0.928* |
| L = 10 s | 1.000 | 1.000 | 0.932* | 0.932* | 0.932* |
| L = 30 s | 1.000 | 1.000 | 1.000 | 1.000 | 0.965 |
| L = 60 s | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

| Parallel queue, sync | D = 1 | D = 2 | D = 4 | D = 8 | D = 16 |
|---|---|---|---|---|---|
| L = 5 s | 1.323! | 1.017 | 1.013 | 1.013 | 1.013 |
| L = 10 s | 2.126! | 1.539! | 1.111 | 1.111 | 1.111 |
| L = 30 s | 5.314! | 3.938! | 2.634! | 1.667! | 1.509! |
| L = 60 s | 10.095! | 7.533! | 5.029! | 2.866! | 2.113! |

Serial queue: asynchronous planning gives ratio 1.000 (the plan is never ready in time) for every L and D, and
synchronous planning is significantly worse and independent of D (1.648, 3.246, 9.622, 19.184 for L = 5, 10, 30,
60 s).

Findings: (1) With a parallel queue, the lookahead needed to benefit is about ceil(L / batch duration)
batches: 2 batches for 5 s, 3 or 4 for 10 s (depth 3 gives 0.953 and depth 4 gives 0.932; see the extended run
below). (2) The stream must also be longer than L: at
L = 30 s a 16-batch stream (about 56 s) gains only 3.5% (not significant), and at 60 s nothing. (3) The achievable
gain is modest (about 7%) because the first batches still run on the fallback. (4) Deep lookahead reduces but
cannot remove the cost of blocking calls: at L = 60 s, D = 16, sync is still 2.1x slower than greedy.
(5) Under a serial queue, lookahead is useless whenever L exceeds the batch duration, because plan k is ready
at about (k + 1) L, later than batch k starts (about 3.5 k): the queue's service rate, not the lookahead, is the
bottleneck. This implies a throughput condition L <= batch duration for serial queues, which we test next.
Shared cloud QPUs are accessed through queues (Section 2), so the serial model may be closer to reality than
the parallel one, but we did not verify the service discipline of any provider.

**Extended run: the serial-queue threshold and depth 3.** We repeated the study on the same 12 streams with
latencies 0.5, 1, 2, 3.5, 5 and 10 s and depths 1 to 4 (`results/lookahead_threshold.csv`, same protocol,
Holm over 96 comparisons; the L = 5 s and 10 s rows reproduce the table above for the shared depths). Median
ratio to greedy-only (* = significantly better, ! = significantly worse; unmarked = not significant):

| Async, D = 1 / 2 / 3 / 4 | Parallel queue | Serial queue |
|---|---|---|
| L = 0.5 s | 0.914* all | 0.914* all |
| L = 1 s | 0.915* all | 0.915* all |
| L = 2 s | 0.919* all | 0.932 all |
| L = 3.5 s | 0.940 / 0.921 / 0.921 / 0.921 | 1.000 all |
| L = 5 s | 0.998 / 0.928* / 0.928* / 0.928* | 1.000 all |
| L = 10 s | 1.000 / 1.000 / 0.953 / 0.932 | 1.000 all |

| Sync, D = 1 / 2 / 3 / 4 | Parallel queue | Serial queue |
|---|---|---|
| L = 0.5 s | 0.924 all | 0.924 all |
| L = 1 s | 0.934 all | 0.934 all |
| L = 2 s | 0.953 all | 0.953 all |
| L = 3.5 s | 1.083 / 0.983 / 0.983 / 0.983 | 1.170! / 1.168! / 1.168! / 1.168! |
| L = 5 s | 1.323! / 1.017 / 1.013 / 1.013 | 1.648! all |
| L = 10 s | 2.126! / 1.539! / 1.224! / 1.111 | 3.246! all |

With a serial queue the benefit disappears between 2 s and 3.5 s, i.e. at the batch duration (about 3.5 s),
as predicted: below it the QPU keeps ahead of the batches and the ratio matches the parallel case (the
0.932 against 0.919 at 2 s is the delay of the first plans), above it the queue falls behind and no lookahead
helps. The threshold is therefore measured to within the grid (2 s to 3.5 s), not just inferred. With a
parallel queue, depth 3 at L = 10 s gives 0.953 and depth 4 gives 0.932; neither is significant against the
larger family of 96 tests, although depth 4 was marked significant in the 80-test table above, so the gain at
L = 10 s is borderline and we do not claim it. The zero-latency gain of about 9% (ratio 0.914) is the
ceiling for the surrogate pick in this stream.

![Lookahead depth and queue model](../figures/fig5_lookahead.png)

### 5.8 Error mitigation (RQ1, RQ3)

A reviewer will ask whether standard error mitigation closes the gap between ideal and noisy QAOA. We tested two
techniques on the expected cost (`experiments/mitigation.py`, `results/mitigation.csv`; objective A, p = 2,
20 instances per size, 8192 shots per circuit; helpers in `quantum_poc/mitigation.py`): (i) readout mitigation,
the exact inverse of the symmetric confusion matrix, assumed known; and (ii) zero-noise extrapolation (ZNE) of
the readout-mitigated energy, from noise scales {1, 2} (linear) or {1, 2, 3} (Richardson, quadratic), where the
scale multiplies the depolarising and readout rates. Mean AR of the expected energy (1 = optimal):

| n | ideal | raw (x1) | readout-mit | ZNE {1,2} | ZNE {1,2,3} |
|---|---|---|---|---|---|
| 10 | 0.847 | 0.803 | 0.807 | 0.827 | 0.837 |
| 12 | 0.846 | 0.799 | 0.802 | 0.822 | 0.832 |
| 14 | 0.831 | 0.792 | 0.794 | 0.808 | 0.816 |

All three improve on raw samples for every size (paired Wilcoxon, Holm over 9 tests, all p < 0.0001). Readout
mitigation recovers 6 to 8% of the ideal-minus-raw gap; ZNE with two scales recovers 43 to 54% and with three
scales 62 to 76%, with the recovered fraction falling as n grows (n = 10: 76%, n = 14: 62%).

So mitigation does close much of the gap in the expected energy, which noise-aware tuning (5.4) did not. Three
caveats limit this. First, it applies to expectation values, not to individual samples: the planner returns the
best sampled bitstring, and mitigation cannot improve which bitstrings are sampled, so best-of-shots quality (the
quantity behind 5.1 and 5.3) is unchanged. Second, ZNE needs 2 to 3 circuit executions per estimate, multiplying
the quantum time and, under a serial queue, the effective latency by the same factor. Third, our noise model is
depolarising plus symmetric readout error, which is the case ZNE handles best (the energy decays smoothly
with the scale) and the confusion matrix is known exactly; on a real device with correlated, non-Markovian
errors and an estimated confusion matrix, the recovered fraction is likely smaller. We therefore treat these
numbers as an upper bound on what these two mitigation methods can recover here.

### 5.9 Real-hardware validation (RQ3)

To check the models against a real device we ran 15 jobs on an IBM Quantum Open Plan device
(`ibm_fez`, 156 qubits; `experiments/hw_timing.py`, `results/hw_timing.csv`, `results/hw_ledger.json`): the
same objective-A, p = 2 QAOA circuits and instances as in 5.6 (5 instances at each of n = 10, 12, 14),
128 shots each, transpiled to the device at optimisation level 1, all submitted in one session on 2026-12-03
with a hard budget of 150 QPU seconds (30 s were charged). Timings are from the service's job timestamps and
exclude local transpilation and client network time.

| | n = 10 | n = 12 | n = 14 | all 15 |
|---|---|---|---|---|
| two-qubit gates after routing | 411 to 423 | 609 to 651 | 847 to 895 | |
| queue wait (s), median | 1.3 | 6.0 | 1.2 | 1.4 (mean 3.8, max 14.0) |
| execution (s), median | 16.7 | 4.2 | 4.4 | 4.3 (max 26.8) |
| round trip (s), median | 18.4 | 10.1 | 5.6 | 10.1 (range 5.1 to 28.2) |
| mean-sample AR, median (device model Sherbrooke) | 0.763 (0.799) | 0.784 (0.780) | 0.776 (0.784) | |
| best-of-128 AR, median (random sampling) | 1.000 (0.963) | 0.996 (0.952) | 0.956 (0.936) | |
| best-of-128 minus random, mean | +0.036 | +0.031 | +0.024 | +0.030 (11 of 15 positive) |

Three observations. (1) *Latency.* A single 128-shot job took a median 10 s end to end, between 5 s and 28 s,
which is longer than our 3.5 s tasks and above the blocking threshold of about 1 s found in 5.2. Charged QPU
time was 2 s per job, so almost all of the round trip is overhead, not circuit execution. Queue waits were
short here (median 1.4 s, at most 14 s), but this is one session on a free plan; busier periods are likely to
be much longer (Section 2 cites queue waits of minutes to a day) and we did not measure them. Under the model
of 5.2 and 5.7, a 10 s latency means blocking would be about 2x slower than greedy on a stream with one batch
of lookahead, and an asynchronous planner would need a lookahead of 3 to 4 batches on a parallel queue to gain
anything (ratio 0.95 to 0.93, not significant); our injected latencies are constant, while the measured ones
vary by a factor of 5. (2) *Noise.* Mean-sample quality on hardware (0.763, 0.784, 0.776) is within about 0.04 of
the Sherbrooke snapshot (0.799, 0.780, 0.784), so the device model of 5.6 is a reasonable predictor for this
device and the generic noise results are not an artefact of the simulator. (3) *Advantage over random sampling.*
Best-of-128 was higher than random sampling in 11 of 15 jobs (mean +0.030, median +0.020; paired Wilcoxon on
the 15 paired differences p = 0.035, a single pooled test not corrected against the rest of the paper). This is
more favourable than the five fake backends of 5.6, where only 1 of 15 comparisons was significant. We did
not investigate why; one candidate is that `ibm_fez` is a newer, lower-error device than the older
127-qubit snapshots, which we did not verify. With 5 jobs per size no per-size test can reach significance, one
device and one session cannot show generality, and random sampling is a weak baseline: the classical
comparison of 5.3 still applies, and we did not run the classical methods on hardware (they need none).

### Figures

`figures/fig1_architecture.png` (framework), `figures/fig2_ar_vs_noise.png` (Section 5.1),
`figures/fig3_latency_vs_ratio.png` (Sections 5.2 and 5.5), `figures/fig4_planner_quality.png` (Section 5.3),
`figures/fig5_lookahead.png` (Section 5.7), `figures/fig6_queue_threshold.png` (Section 5.7, extended run) and
`figures/fig7_devices_mitigation.png` (Sections 5.6 and 5.8).

![Serial versus parallel queue threshold](../figures/fig6_queue_threshold.png)

![Device snapshots and error mitigation](../figures/fig7_devices_mitigation.png)

## 6. Discussion and Limitations

- No evidence of quantum advantage; results are conditional and mostly negative for blocking use.
- Scale: 6 to 14 qubits (at n = 10 the state space has 1024 elements and can be enumerated).
- The main noise model is generic; five device calibration snapshots (5.6) were also tested. Angles are tuned
  noise-free; a limited noise-aware refinement (60 evaluations) made no difference. Readout mitigation and ZNE
  (5.8) recover part of the expected-energy gap in simulation, but cannot improve best-of-shots and were tested
  only on a depolarising model, so they are an upper bound for real devices.
- Two scenarios (2 robots; a single 3.5 s task and streams of 8 and 16 batches with 1 to 16 batches of lookahead);
  latencies and the parallel/serial queue models are assumptions, not measurements. The serial-queue
  threshold was measured on a grid of 0.5 to 10 s. Holm correction was applied in all studies; significance
  depends on the family of tests (the L = 10 s, depth-4 gain is significant in an 80-test family but not in 96).
  The shot sweep now covers n = 10, 12 and 14.
- The surrogate quality limits QAOA; non-Ising costs may need deeper encodings.
- Real hardware was used only in Section 5.9: 15 jobs, one device (`ibm_fez`), one session, 5 jobs per size,
  so per-size tests are impossible and queue times are a single sample from a lightly loaded free plan. The
  device-model results (5.6) approximate but do not replace real-device behaviour, queue times or drift.

## 7. Conclusion

A quantum planner can be integrated safely only asynchronously with a fallback, and only helps when its
latency is hidden behind earlier work: with a parallel QPU queue the lookahead must span about L divided by the
task duration, the stream must outlast L, and with a serial queue no lookahead helps once L exceeds the task
duration. Blocking
calls are harmful beyond about 1 s on a single task and beyond about 5 s with lookahead. The solution-quality
benefit is small and matched or beaten by simple classical samplers and local search, and it shrinks with
problem size as noise grows. A small hardware validation measured a median 10 s round trip per job, well above
the blocking threshold, and a sample quality consistent with the device model. The framework makes these
trade-offs measurable for other simulators and backends.

## Reproducibility

Code: `quantum_poc/`, `experiments/`. The full list of commands is in `README.md`; for example
`python experiments/qaoa_sweep.py 30 6,8,10,12,14 results/qaoa_sweep30.csv 128` and
`python experiments/latency_study.py 40 10 results/latency_v3.csv`. Seeds are fixed per instance. Environment: WSL2 Ubuntu, Python 3.14, Qiskit 2.6.2, Qiskit Aer 0.18.4,
PyBullet. Exact versions are pinned in `requirements.txt`. Hardware runs need an IBM Quantum account and
`QISKIT_IBM_TOKEN` in the environment; the raw hardware job log is `results/hw_ledger.json`. Code release: tag `v0.5`.

## Remaining work before submission

1. Read the sources that are still unreadable: the Springer multi-robot QAOA chapter (login needed), the
   Research Square human-robot preprint (not found), and the 2026 JIUS survey; search
   ICRA/IROS/IEEE Quantum Week proceedings (IEEE Xplore) directly.
2. Optional: more hardware data (about 570 of the 600 free QPU seconds per 28 days remain): jobs at different
   times of day for queue-time variability, a second device, and more jobs per size so that per-size tests are
   possible.
3. Optional: stronger tuning than the 60-evaluation refinement in 5.4; mitigation on a non-depolarising noise
   model or on hardware.
4. Regenerate the figures with the new studies (5.6 multi-device, 5.7 threshold, 5.8 mitigation); put the
   figures into the venue template.
5. Post to arXiv and submit to a workshop.

Done: noise sweep with CIs and Holm correction, shot-budget sweep at n = 10, 12 and 14, classical re-rank
comparison at n = 10, 12 and 14, Holm correction of the latency study, noise-aware tuning, long-task stream
scenario, device-model study on five snapshots, lookahead-depth and serial-queue-threshold study, error
mitigation, hardware validation on one IBM device (15 jobs), figures, related-work draft verified against the readable sources, proofreading pass, repository
with pinned requirements, unit tests (26), CI workflow, one-command rerun script.
