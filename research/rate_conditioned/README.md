# Rate-conditioned TOMAS emulator (research branch)

> **Status: research.** Validated on one benchmark scenario in a 5-day box and 30-day coupled runs.
> Not validated beyond 30 days with perturbed rates, nor coupled at rates beyond ±10 %. Weights are not
> in git and not yet on the Hub. Paths in the scripts are those of the development machine.

## What this is for

The shipped `tomas40` emulators replace six hours of TOMAS microphysics with one network call. They are
fast, but they are a single black box: there is no way to ask *"how much of this result depends on the
coagulation rate?"* or *"what would a 30 % error in the SO2 oxidation rate do to particle size?"*.
Answering that with the numerical model costs about ten times more per run.

This branch adds four dials to the emulator, one per process:

| dial | process | meaning |
|---|---|---|
| `PROC_SCALE_CHEM` | SO2 + OH -> H2SO4 | the process runs `k` times faster inside every 360-s step |
| `PROC_SCALE_NUCL` | binary nucleation | same |
| `PROC_SCALE_COAG` | coagulation | same |
| `PROC_SCALE_COND` | H2SO4 condensation | same |

`k` is exactly what the numerical model means by it (TOMAS-JAX `fast`, process `p` integrated with
`dt * k_p`), so every emulator answer has a numerical reference. Trained range: 0.01 to 100.

## How it differs from the existing emulators

1. **It takes the process rates as inputs.** `r7a`, `g2b`, `cs_b` and the `bintf_*` models have no rate
   input; their response to any rate change is zero by construction.
2. **At normal rates it is the existing emulator, bit for bit.** With all four rates at 1 the unmodified
   student (`r7a`) runs alone. Nothing is retrained, and the cost is the same.
3. **It is not one emulator per process.** That was the original idea and it was tested first
   (`per_process_360s/`). Chaining separate 6-hour process emulators fails because the processes interact
   within the step: operator splitting at 6-hour blocks, with the numerical scheme itself, puts plume
   number above 50 nm 35 % high after 5 days. Per-process emulators only work at the 360-s inner step,
   where they are about 5x slower than the 6-hour transformer (estimate, scaled from box timings) and gave no accuracy benefit that
   survived for the smallest particles. One network that sees all four rates has no splitting error.

## Structure

```
all k == 1        y = student(s, c)                                   # r7a, unchanged
otherwise         y = F(s, c, k) + (1 - w) * mask * (student(s, c) - F(s, c, 1))
```

* `F` is a second transformer of the same design as the student (PackTF: 40 bins packed 4 per token,
  one gas token, width 256, 4 layers, 2.1 M parameters) with four extra condition channels `ln k`.
* `w` is a smoothstep of `max_p |ln k_p|` between ln 1.5 and ln 4. Near `k = 1` the answer is the
  student plus the *difference* of two calls of `F`, so a 10 % perturbation is consistent with the
  normal-rate run. Beyond a factor of 4, `F` runs alone.
* `mask` restricts the correction to bins populated in both normal-rate answers.
* After the network, the existing chemistry projection runs with the same rates: exact SO2 loss with
  `k1 * k_chem`, the replay of the H2SO4 gas steps with nucleation uptake `* k_nucl` and condensation
  sink `* k_cond`, and exact sulfur closure. Cells routed to the numerical scheme get the same rates.

Code: `rkmodels.py` (`Hybrid`), and for the coupled model the `feat/process-rate-scaling` branch of
[AIDE-SAI](https://github.com/reflective-org/AIDE-SAI) (`student_lib.py`, `tomas_emulator.py`,
`tomas_fast.py`; set `EMU_RATE_NET=hybrid:<F checkpoint>` and `PROC_SCALE_*`).

## Training data

All labels are numerical (60 x 360 s loop, identical to `fast_step` at `k = 1` to 4.5e-10; coagulation
substep cap raised from 256 to 32768, which rates of 100 need).

| set | script | content |
|---|---|---|
| `rk`, `rkw` | `gen_rk.py`, `gen_rkw.py` | one 6-h step at random rates, 0.5-2 and 0.01-100 |
| `rkp`, `rkpw` | `gen_rkp.py`, `gen_rkpw.py` | the same state labelled at `k = 1` and at `k` (pairs) |
| `rkt`, `rktb` | `gen_traj.py` | states along 5-day numerical runs at rate `k`, labelled at `k` and at `k = 1` |
| `rk2`, `rk2b` | `gen_rk2.py` | pairs and trajectories from all 21 student training sets; 1, 2 or 4 processes perturbed |

The benchmark scenario (6 Tg SO2/yr at 30 N/S, CESM meteorology 1996-97) is never a training source.

**The `k = 1` relabelling of trajectory states is essential.** Without it the network learns to infer the
rate from the state (a state produced by a slow-coagulation run always came with the slow-coagulation
answer), `F(k) - F(1)` collapses after a few steps, and the 5-day response of sub-10 nm number to
chemistry falls from 2.75 to 0.04 (`diag_f1.py` shows the mechanism).

## Results (checkpoint `rk_w4`; numerical reference in every row)

Normal rates: identical to `r7a` (5-day box and 30-day coupled run, maximum difference 0.0).

30-day coupled run, each rate at 0.9 and 1.1, elasticity `d ln X / d ln k` at day 30:

| response | numerical | emulator |
|---|---|---|
| AOD to chemistry | +0.075 | +0.073 |
| SO2 burden to chemistry | -0.485 | -0.485 |
| effective radius to coagulation | +0.138 | +0.126 |
| number burden to coagulation | -0.52 | -0.60 |
| number burden to condensation | -1.117 | -1.123 |
| H2SO4 burden to condensation | -0.68 | -0.65 |
| number burden to nucleation | +0.39 | +0.37 |
| AOD to coagulation | +0.027 | **-0.015** |

5-day box at extreme rates, emulator / numerical - 1 (plume / belt / background cells):

| rate | effective radius | number > 50 nm |
|---|---|---|
| coag x0.01 | +6 / +5 / +1 % | 0 / 0 / 0 % |
| coag x100 | -5 / -2 / -1 % | -15 / -2 / -4 % |
| chem x10 | -11 / +1 / +1 % | -15 / -21 / -6 % |
| chem x100 | -19 / -1 / +2 % | -4 / -3 / -3 % |
| cond x0.01 | -5 / -2 / -1 % | +7 / 0 / 0 % |
| nucl x100 | -3 / -1 / 0 % | +7 / 0 / 0 % |

One 6-hour step on held-out rows of all 21 scenario sets (`eval_sets.py`): the error of the rate
response is 0.16 of the true response overall (0.02 to 0.52 by set, six rate cases per set), and the
answer itself is within 1.6 % for number and 0.5 % for mass above 100 nm.

Checkpoint `rk_w5` adds the `rk2` sets. Its per-scenario and box scores are within noise of `rk_w4`;
it has not been through the coupled sweep, so `rk_w4` is the validated one.

## Known weak spots

* AOD and forcing response to coagulation has the wrong sign in the coupled run (both numbers small).
* Chemistry at 10x and above over several days: effective radius 11-19 % low in the plume.
* Particles below 50 nm at extreme rates: errors of tens of percent up to factors.
* The 10-30 nm band over-responds to chemistry and condensation at +-10 %.
* Cost at rates within a factor of 4 of normal: three network passes instead of one.
* The step between the two regimes (at a factor of 4) has not been tested for a visible jump.
* Background (no-injection) drift of the base emulator is unchanged: this work does not address it.
* A rate multiplier is global and constant. Errors in the *form* of a process, or rates that vary in
  space or time, are outside what was trained and tested.

## What was tried and rejected

* Separate per-process emulators chained at 6 hours (splitting error, above).
* Per-360-s process MLPs (`per_process_360s/`): better than the transformers for mass above 100 nm over
  5 days, but total number runs away and the cost is 60 calls per 6 hours.
* Fine-tuning the student itself with rate inputs: good response, but worse than `r7a` at normal rates.
* An additive log-space response network on top of the student (`rk_dtrain.py`): exact at `k = 1` and
  the best response near it, but it amplifies the student's errors in depleted bins at extreme rates.

## Files

* `procprof.py` numerical split loop with per-process rate scaling, budgets and timing.
* `gen_*.py`, `build_*.py` label generation and dataset assembly; `rk_train.py` training of `F`
  (the student recipe plus four condition channels); `rkmodels.py` model definitions and loaders.
* `eval_rk.py`, `eval_rkw.py`, `eval_break.py`, `eval_sets.py` one-step falsifiers (a model with no
  rate response scores 1.0); `diag_f1.py`, `diag_traj.py` rate-inference diagnostics.
* `box5d.py`, `box_an.py`, `boxw_an.py`, `phys5d.py`, `phys5dw.py` 5-day box rollouts of the deployed
  step against numerical; `wide1.py` validity of the numerical scheme at rates 0.01-100.
* `coupled/` launchers and analysis for the numerical rate sweep and the emulated sweep.
