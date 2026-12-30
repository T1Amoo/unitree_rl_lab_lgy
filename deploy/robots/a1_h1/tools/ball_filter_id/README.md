# A1 ball-filter offline identification

This directory contains the causal AEKF shadow fit and bounded one-factor A/B
tools.  They compare against the exact recorded `gate_pred` baseline and are
offline only: no ROS publication, camera-service mutation, robot control, or
cloud-training mutation.

Time contract:

- filter dynamics use `camera_relative_source_local_ns`;
- the causal policy snapshot is reconstructed as
  `timing_1 - timing_5 / 1000` (system-clock telemetry stamp minus that tick's
  compute time);
- a policy tick can only consume a frame when
  `camera_relative_recv_epoch_ns <= policy_snapshot`;
- the state is propagated from that source timestamp to the policy snapshot
  once, so the roughly 53 ms exposure/transport age is not counted twice.

The first static-diagonal Q/R fit is retained as a rejected baseline.  The
current bounded tools are:

- `screen_aekf_phase_ab.py`: phase-Q, far-depth R and bounce-covariance A/B;
- `screen_aekf_table_bounce_ab.py`: one-factor table horizontal velocity
  retention (`bounce_ch`) A/B;
- `effective_table_bounce_ode.py`: shared-contact, fixed-gravity/drag joint ODE
  fit for the pre/post table-bounce velocities;
- `fit_effective_table_bounce.py`: session-blocked per-ball effective `C_h`
  feasibility screen.  Post-bounce frames form labels only; v7 may be supplied
  as report-only `--posthoc` data;
- `audit_effective_ch_uncertainty.py`: delete-one shared-contact ODE refits and
  train-only hierarchical session bootstrap for label stability.  Development
  validation and v7 posthoc never enter its baseline fit or selection;
- `aekf_static_mode_bank.py`: pure-offline fixed three-mode Bayesian bank for
  `C_h=[0.60,0.65,0.70]`, with per-ball prior `[0.25,0.50,0.25]`, tempered
  likelihoods and no Markov mode switching;
- `screen_aekf_static_mode_bank.py`: actor-gated comparison of the recorded
  baseline, fixed `C_h=0.65/0.70`, prior-weighted `eta=0` bank and adaptive
  `eta=0.25` bank.  The three filters share accept/reject/reacquire decisions;
  each mode is propagated and projected independently before fusion;
- `aekf_gate_replay.py`: exact offline transcription of the deployed C++ actor
  gate configuration (`confirm=1`, `coast=5`, `vx_away=-0.50`, `y_abs=0.35`,
  logarithmic-drag first-bounce prediction);
- `screen_aekf_continuous_admission.py`: gap-only continuous-trace gate replay
  plus equal-denominator `0/1/2/5 ms` AEKF-output-delay sensitivity.  Position
  jumps and non-positive source-time packets never create optimistic resets.
- `audit_distance_dependent_r.py`: session-isolated, leave-one-out local
  polynomial audit of distance-dependent high-frequency repeatability.  It
  fails closed unless an independent per-frame reference exists; current
  single-camera dynamic tracks therefore produce a diagnostic proxy, never a
  calibrated physical `R(distance)`.
- `aekf_hit_residual.py` and `screen_aekf_hit_residual.py`: bounded causal
  hit-plane residual screen comparing zero, weighted ridge and a tiny MLP.
- `screen_aekf_residual_phase_gate.py`: second-stage train-session-OOF screen
  for per-axis residual shrinkage, a causal 150 ms full-target EMA, a 100 ms
  target lock, and a stateless taper negative control.  It reuses the frozen
  residual artifact/continuous ledgers, never the raw robot CSVs; v7 remains
  posthoc-only and cannot select a profile.
- `audit_aekf_residual_y_ablation.py`: validation-seen development audit that
  zeros only the y residual (A3), retains the frozen z/t shrink and causal EMA,
  and compares it with fixed AEKF/A1/A4.  Its status is capped at
  `DEVELOPMENT-FREEZE-CANDIDATE`; a new final holdout is always required.
  Training is whole-session split and per-ball equal-weighted; `100--200 ms`
  is the primary window, `200--300 ms` support, `300--400 ms` low weight, and
  `50--100 ms` is admission-only stability.  v7 may be posthoc only.

Every AEKF method warms its own actor gate from the clean camera-track start,
then crops the fixed 0.65 s metric window.  `raw_filter_*` keeps the pre-gate
projection, `method_gate_*` records what the actor would see, and
`recorded_gate_*` preserves the deployed alpha-beta evidence.  The legacy
clean-track reset is an offline anti-contamination boundary, not an exact copy
of continuous deployment.  Formal admission therefore also runs the continuous
tool above: only positive source/receive gaps over 250 ms reset; jump-only
boundaries must pass five-frame reacquisition and out-of-order source packets
stay in-epoch for reject/continue.  `first_actor_available` may include old-ball
coast, while `first_current_ball_available` requires current-track posterior
provenance.  Both include policy/actor-gate waiting and are not a pure filter
reacquisition latency.  Recorder receipt remains only a proxy for a future AEKF
input/DDS receipt, so the explicit delay sweep is a sensitivity bound rather
than an online timing measurement.

The optimizer caches immutable NumPy tracks and skips state-history allocation
while scoring candidates. Differential-evolution polishing is disabled by
default because the innovation/reacquisition gates make this loss non-smooth;
`--polish` is available only for an explicitly requested diagnostic run and its
use is recorded in `dataset_manifest.json`.

Run the tests:

```bash
cd deploy/robots/a1_h1/tools/ball_filter_id
python3 -m pytest -q \
  test_fit_aekf_shadow.py \
  test_aekf_diagnostics.py \
  test_aekf_gate_replay.py \
  test_aekf_continuous_admission.py \
  test_aekf_static_mode_bank.py \
  test_screen_aekf_static_mode_bank.py \
  test_audit_effective_ch_uncertainty.py \
  test_fit_effective_table_bounce.py \
  test_effective_table_bounce_ode.py \
  test_audit_distance_dependent_r.py \
  test_aekf_hit_residual.py \
  test_screen_aekf_residual_phase_gate.py \
  test_audit_aekf_residual_y_ablation.py
```

The v6 recordings use `--hit-plane-x -1.243`.  The v7 low-load posture has a
different plane (`-1.335682538695`) and must be fitted/evaluated with its own
manifest; v6 and v7 labels must never be mixed.

Current 2026-08-11 conclusion: static fitted Q/R, phase-Q and the coarse
all-axis far-depth R are NO-GO.  Five-frame causal reacquisition is retained.
The bounded candidate is `bounce_velocity_std=0` plus provisional table
horizontal retention `bounce_ch=0.65`; it materially improves mean timing but
still misses the `t_hit P95 <= 40 ms` admission line after continuous replay;
the 5 ms output-delay sweep has only a small coverage effect, while test z and
false-yz regress.  It is therefore not an online or training default.  The
joint-ODE feasibility fit produced 95 old-train
quality labels (82 scalar-suitable), with median effective `C_h=0.696`; the
low-capacity pre-bounce model was worse than a constant in both train-session
LOSO folds.  Thus `0.65` is an AEKF effective compensation, not a directly
identified Isaac/PhysX material coefficient, and per-ball regression is also
NO-GO.  Delete-one refits show that most accepted labels themselves are stable
(train 74/82 and v7 posthoc 17/19), but there are still too few independent
sessions and labels for physical identification.  The fixed three-mode bank is
also NO-GO: adaptive and fixed-prior mixtures are practically identical, while
stress timing and test false acceptance regress relative to fixed `C_h=0.65`.
The next offline work must target causal bounce/direction-phase recapture and
phase-aware process/measurement models, while keeping the actor input unchanged.

The 2026-08-11 distance audit found a strong depth-axis repeatability trend
(roughly 3.2--4.1 mm near 0.65 m versus 23.1--25.1 mm near 2.88 m), but the
recordings have no independent per-frame truth, only 2/1 train/validation
sessions, and an unstable y profile across detrenders.  Physical
`R(distance)` and even the proxy are therefore NO-GO for online use.  The first
bounded residual screen used 201 independent train balls.  Its tiny MLP
improved the v6 test primary-window y/z/t MAE and v7 posthoc results, but
regressed validation y, stress timing, and missed the declared 50--100 ms jump
reduction.  It is also NO-GO.  These results establish feasibility signal, not
deployment admission; freeze a candidate before collecting a new final
holdout of at least 50 strict crossings.

The continuous causal phase screen subsequently selected
`A1=(y*1.0,z*0.75,t*0.50)` plus a one-way late-phase entry at 150 ms and a
50 ms EMA over the complete actor target.  It reduced 50--100 ms continuous
YZ jump by 56--77% versus fixed AEKF and improved test/v7-posthoc mean errors,
but validation y ball-MAE regressed from 3.60 to 5.60 cm.  The validation-seen
y-off A3/A4 ablation repaired that one mean but regressed stress tails and v7
posthoc false-YZ/clamp diagnostics.  Both screens are therefore NO-GO.  Stop
tuning against these already-opened sessions: the unresolved effect is a
session-dependent y residual, and the next useful evidence is new independent
v7 sessions, not a larger model or another posthoc scale sweep.
