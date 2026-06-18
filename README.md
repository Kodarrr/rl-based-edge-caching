# DDQN-Based Adaptive Service Caching for Mobile Edge Computing

A Double Deep Q-Network (DDQN) agent for intelligent service caching at the edge in a Mobile Edge Computing (MEC) environment. The agent learns to decide — for each incoming task — whether to fetch and cache a service at the edge node or serve it from the cloud, with the goal of minimising total service latency.

---

## Overview

In MEC systems, services (microservices, ML inference models, etc.) can be pre-cached at an edge node to avoid expensive cloud round-trips. The challenge is deciding *which* services to cache given a limited cache capacity and a stream of heterogeneous task requests with dependencies.

This notebook trains a DDQN agent on a real job-trace dataset and benchmarks it against four classical admission-aware caching baselines: **ARC**, **W-TinyLFU**, **LeCaR**, and **Cache-on-2nd-Hit**.

---

## Repository Structure

```
├── mewmew__1_.ipynb          # Main notebook (all experiments)
├── figures/                  # Auto-generated plots (created on first run)
│   ├── fig1_training_curves.png
│   ├── fig2_test_comparison.png
│   ├── fig3_*                # Multi-seed training curves (mean ± std)
│   ├── fig4_*                # Policy comparison with error bars
│   ├── fig7_*                # Scalability analysis (M services)
│   ├── fig8_cache_sensitivity.png
│   └── ...
└── README.md
```

---

## Dataset

The notebook reads from a Kaggle-hosted CSV:

```
/kaggle/input/datasets/hamimkhandakar/kijaniiiii/jobs_prepared_final_kaggle.csv
```

**Required columns:** `job_name`, `task_name`, `service`, `plan_cpu`, `plan_mem`, `execution_time`, `fetch_cost`

The dataset is pre-processed to:
- Parse intra-job task dependencies from `task_name` (format: `<Letter><id>[_<parent_id>...]`)
- Topologically sort tasks within each job so parent tasks always precede children
- Add a `dep_out` column (number of child tasks depending on each task)
- Derive `edge_latency` (~2–8 ms, CPU-scaled) and `cloud_latency` (~8–18 ms, memory-scaled)
- Apply a job-aware 70/30 train/test split (no job is split across train and test)

---

## Environment

`EdgeCacheEnv` is a custom Gym-style environment. At each step the agent receives an observation and outputs a binary action.

### Observation Space (size = 7 + NUM\_SVC)

| Index | Feature | Description |
|-------|---------|-------------|
| 0 | `edge_latency / 20` | Normalised edge serving cost |
| 1 | `cloud_latency / 20` | Normalised cloud serving cost |
| 2 | `popularity` | Relative request frequency of the service so far |
| 3 | `recency` | Normalised time since the service was last seen |
| 4 | `is_cached` | 1 if the service is already in the edge cache |
| 5 | `fill` | Current cache occupancy (0–1) |
| 6 | `dep_signal` | Normalised out-degree (how many child tasks depend on this service) |
| 7+ | one-hot | Service identity vector |

### Action Space

| Action | Meaning |
|--------|---------|
| 0 | Serve from cloud (do not cache) |
| 1 | Fetch to edge cache, then serve locally |

### Cost Model

| Situation | Latency |
|-----------|---------|
| Cache **hit** | `edge_latency` |
| Cache **miss**, action = 1 (cache it) | `edge_latency + fetch_cost` |
| Cache **miss**, action = 0 (cloud) | `cloud_latency` |

Eviction policy on a full cache: **LRU**.

---

## Agent

A **Double DQN** with the following design choices:

- **Network:** two hidden layers of 128 units each (ReLU activations)
- **Loss:** Huber (SmoothL1) — more robust to reward outliers than MSE
- **Optimiser:** Adam, lr = 5×10⁻⁴
- **Replay buffer:** 20 000 transitions, batch size 128
- **Target network:** hard-synced every 500 gradient steps
- **Exploration:** ε-greedy with exponential decay (1.0 → 0.05, ×0.97 per episode)
- **Discount:** γ = 0.99

A scalable variant (`QNetScaled` / `DQNAgentScaled` / `EdgeCacheEnvScaled`) replaces the one-hot service encoding with a learned **embedding** (dim 16), reducing the observation to a fixed size-8 vector regardless of catalogue size.

---

## Baselines

All four baselines share the same cost model as the DDQN agent:

| Baseline | Strategy |
|----------|----------|
| **ARC** | Adaptive Replacement Cache — self-tunes the recency/frequency split via ghost lists |
| **W-TinyLFU** | Window + Count-Min sketch with decay; blocks one-hit wonders |
| **LeCaR** | Online learning over LRU and LFU experts via exponential weights |
| **Cache-on-2nd-Hit** | Admits a service only after its second request |

---

## Experiments

### 1 — Main Training & Evaluation
Trains DDQN for 120 episodes on the training split and evaluates greedily on the test split alongside all four baselines. Produces `fig1` (training curves) and `fig2` (test comparison bar charts).

### 2 — Ablation Study
Re-trains DDQN 8 times, each time zeroing out one (or two) observation features, to quantify each feature's contribution to cache quality. Produces `fig3_ablation_bars.png` and `fig4_ablation_importance.png` (horizontal bar chart of latency impact).

### 3 — Multi-Seed Statistical Evaluation
Runs the full training and test pipeline 5 independent times with different random seeds. Reports mean ± std and 95% CI for hit rate, total latency, and latency saved. Produces shaded training-curve plots (`fig3_*`) and error-bar comparison plots (`fig4_*`).

### 4 — Scalability Analysis (M ∈ {200, 300, 400, 500})
Re-clusters the dataset into M service groups via KMeans, trains the embedding-based `DQNAgentScaled`, and records latency, hit rate, training time, inference time per step, observation memory, and parameter count. Compares against ARC as a model-free reference. Produces `fig7_*`.

### 5 — Cache-Size Sensitivity (capacity ∈ {7, 9, 12, 15})
Trains a fresh one-hot DDQN for each candidate cache size and evaluates against ARC and a simple LRU baseline. Produces `fig8_cache_sensitivity.png`.

---

## Requirements

```
python >= 3.9
torch
numpy
pandas
matplotlib
scikit-learn   # for scalability experiment (StandardScaler, KMeans)
```

Install with:

```bash
pip install torch numpy pandas matplotlib scikit-learn
```

---

## Configuration

All hyperparameters are collected at the top of the notebook under the `CONFIG` cell:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CACHE_SIZE` | 5 | Edge cache capacity (number of services) |
| `EPISODES` | 120 | Training episodes |
| `LEARNING_RATE` | 5e-4 | Adam learning rate |
| `GAMMA` | 0.99 | Discount factor |
| `BATCH_SIZE` | 128 | Replay buffer sample size |
| `MEMORY_SIZE` | 20 000 | Replay buffer capacity |
| `TARGET_SYNC` | 500 | Hard target-network update interval (steps) |
| `EPS_START / END / DECAY` | 1.0 / 0.05 / 0.97 | ε-greedy exploration schedule |
| `REWARD_SCALE` | 10.0 | Reward normalisation factor |

---

## Output Figures

All plots are saved to `./figures/` automatically.

| File | Content |
|------|---------|
| `fig1_training_curves.png` | Episode reward, hit rate, latency saved during training |
| `fig2_test_comparison.png` | Bar chart: DDQN vs baselines on the test split |
| `fig3_ablation_bars.png` | Ablation study: latency & hit rate per feature configuration |
| `fig4_ablation_importance.png` | Feature importance ranked by latency gap |
| `fig3_combined_training_curves.png` | Multi-seed training curves with ±1 std shading |
| `fig4_combined_policy_comparison.png` | Policy comparison with DDQN error bars |
| `fig7_combined_scalability_analysis.png` | 6-panel scalability study (latency, hit rate, time, memory, params) |
| `fig8_cache_sensitivity.png` | Latency & hit rate vs cache capacity for DQN / ARC / LRU |

---

## Citation

If you use this code in your research, please cite accordingly. This notebook is part of a study on dependency-aware reinforcement learning for adaptive service caching in Mobile Edge Computing, targeting ICCA 2026.
