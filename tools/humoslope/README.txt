W1196 HumoSlope implementation
============================

This is a W1196 adaptation of https://arxiv.org/html/2607.07830v1, not a claim to
reproduce the G1 results or the authors' undisclosed settings. Reference reviewed:
https://github.com/tianfang772/Humoslope/tree/09eddbe7b2b45c1219d58bf3b3a19f7f67bae8ad
The implementation uses our existing Isaac Lab 2.3.2 / Isaac Sim 5.1 / Python 3.11
biped environment; no MjLab installation or dependency upgrade is needed.

Implemented contracts
---------------------
Stage I: mixed flat/ridge/trough tracks, terrain-aligned point-mass ZMP surrogate,
force-weighted support anchor and dominant-stance-foot normal. Invalid contact,
near-singular intersections, and freshly reset derivative history are masked.
Stage II: no ZMP reward; H49 + paper PCA5 privileged critic; slope-conditioned
CoM-height, directional work allocation and calibrated swing-flexion priors.
Actor-only transfer includes actor normalization and exploration parameters;
the critic, critic normalization, optimizer, iteration and curriculum are fresh.

Actor: unchanged V8 47 x 15 = 705, including gait phase; 12 outputs, 50 Hz.
Critic: 62 x 15 + 49 x 15 = 1665 in Stage I; plus 5 x 15 = 1740 in Stage II.
PCA5 is [heading_slope, heading_bank, abs(slope), is_up, is_down]. Mirroring flips
bank only; H49 flips across y. Both PPO data augmentation and mirror loss remain.
History/phase retention is a W1196 adaptation, not the reference repo interface.

Actuation: require the same accepted V8 parameter/validation/selection hashes;
12 official PaceDCMotor actuators, same PD, torque-speed envelope, per-joint fits,
two extra-delay groups and L5/R5 zero-bias randomization. No actuator refitting.
Hardware launcher remains deploy/start_real.sh, policy selected in common.yaml.
Generated smoke policies are DIAGNOSTIC ONLY and must not be deployed.

Engineering choices (not paper constants)
-----------------------------------------
- Flat spawn within +/-0.2 m of the center of a +/-1.25 m exact flat platform.
- Initial longitudinal grade scope 0..15 degrees; 10 levels, row zero flat.
- Stage I flat/ridge/trough proportions .4/.3/.3. Stage II flat .3, ridge/trough
  .25 each, left/right bank .1 each. Bank at most +/-3 degrees; 4 mm surface wave.
- Stage II ramp length randomized 1..1.5 m, plateau .3.. .7 m. Held-out evaluation
  ramp length 1.75 m, plateau .25 m; it is NOT the paper's 35 m track.
- Friction randomization .4..1.3 (V8 was .1..1.3); do not accidentally train
  15-degree quasi-static climbs with friction below tan(15deg). Low-friction
  failures can be evaluated explicitly with --eval-friction, not hidden.
- Existing commands retained: vx [-.3,.5], vy [-.3,.3], yaw [-1,1]. No widening.
- Terrain curriculum requires sustained translation, tracking and reaching the
  ramp. Standing episodes cannot promote; fallen translating episodes demote.
- Crossing |x|=5.75 m or |y|=2.75 m relative to spawn truncates the episode
  before unrelated neighboring terrain seams, rather than counting it as a fall.
- World-horizontal foot penalty replaced by contact-gated slope alignment;
  vertical velocity penalty measures support-normal velocity; upright penalty
  reduced from -1 to -.3. Stage II replaces fixed base height with full-body CoM.
- ZMP sigma .04 m, weight .3, contact threshold 5 N; Stage II weights .5/.10/.15.
- Nominal CoM height .3856 m above sole plane is derived from W1196 nominal FK;
  this is not root height .51722 m. Sole anchor offset [.056,0,-.0155] m.
- CoM up/down offsets .025/.020 m, width .025 m; swing width .12 rad.
- Heading-relative PCA remains paper-shaped. Reward ascent/descent follows
  commanded translation, so reversing and sideways travel have correct signs.
- Propulsion/swing priors require a translation command and actual progress;
  calibrated forward swing prior is limited to forward-dominant commands.
  Zero commands retain the V8 stepping task, not a new stationary-standing task.
- Hip flexion convention is -joint_1_rad. Calibration MUST use this convention.

Commands (run from repository root; no long training started by this implementation)
---------------------------------------------------------------------------------
conda activate biped
export OMNI_KIT_ACCEPT_EULA=YES

Use a package with all three frozen evidence files:
HUMOSLOPE_PACE=deploy/policies/w1196_walk_v8_flat_49500

Independent tests:
python -m pytest -q tests/humoslope

CPU smoke without interrupting another GPU training process:
python tools/humoslope/run.py --mode smoke --stage 1 --num-envs 4 --steps 16 \
  --pace-package "$HUMOSLOPE_PACE" --output reports/hs_stage1_smoke --headless --device cpu

Stage II smoke uses placeholder fit ONLY with this explicit flag:
python tools/humoslope/run.py --mode smoke --stage 2 --allow-uncalibrated-smoke \
  --checkpoint reports/hs_stage1_smoke/model_0.pt --num-envs 4 --steps 16 \
  --pace-package "$HUMOSLOPE_PACE" --output reports/hs_stage2_smoke --headless --device cpu

Both smoke modes perform one PPO update, check finite observations/models,
partial-reset isolation, symmetry integration and export TorchScript/ONNX.
Smoke checkpoints cannot seed formal Stage II or supply admitted calibration.
Outputs must not exist already; use a fresh path for each run.

Stage I training (only execute after choosing the experimental plan):
python tools/humoslope/run.py --mode train --stage 1 --num-envs 2048 --iterations 10000 \
  --pace-package "$HUMOSLOPE_PACE" \
  --checkpoint logs/rsl_rl/w1196_v8_flat_local/2026-11-10_17-16-48_from20000_2048_seed42/model_49500.pt \
  --output logs/rsl_rl/w1196_humoslope/stage1_run --headless --device cuda:0

Omit --checkpoint for a from-scratch Stage I control. --checkpoint is ALWAYS
actor-only initialization, not interrupted-training resume. Save interval is 100.
The checkpoint folder must contain provenance.json with matching PACE SHA.

Collect Stage-I swing calibration (replace model_9900.pt with a validated choice):
python tools/humoslope/run.py --mode collect --stage 1 --num-envs 64 --steps 3000 \
  --pace-package "$HUMOSLOPE_PACE" \
  --checkpoint logs/rsl_rl/w1196_humoslope/stage1_run/model_9900.pt \
  --output reports/hs_stage1_calibration --headless --device cuda:0
python tools/humoslope/calibrate.py reports/hs_stage1_calibration/rollout.csv \
  --output reports/hs_stage1_calibration/swing_fit.json

Collection is simulation-only, forward .3 m/s, flat spawn, random grades, no
pushes. Only episodes reaching 5.25 m contribute; at least three traversals are
required. The fitter requires valid terrain, supported swing, actual progress,
and coverage of 1..5, 5..10, 10..15 degrees. It reports 75/80/85/90 percentile
sensitivity and uses 80 by default. Insufficient successful coverage is an error,
not a reason to fill missing coefficients with zero. Correlated trajectory
samples do not establish generalization; inspect trajectories and held-out runs.

Stage II training:
python tools/humoslope/run.py --mode train --stage 2 --num-envs 2048 --iterations 10000 \
  --pace-package "$HUMOSLOPE_PACE" \
  --checkpoint logs/rsl_rl/w1196_humoslope/stage1_run/model_9900.pt \
  --swing-fit reports/hs_stage1_calibration/swing_fit.json \
  --output logs/rsl_rl/w1196_humoslope/stage2_run --headless --device cuda:0

The calibration must match the exact Stage-I checkpoint and PACE hashes.
Neither a V8 checkpoint nor an uncalibrated placeholder may directly start Stage II.

Evaluation:
python tools/humoslope/run.py --mode evaluate --stage 2 --num-envs 32 \
  --pace-package "$HUMOSLOPE_PACE" \
  --checkpoint logs/rsl_rl/w1196_humoslope/stage2_run/model_9900.pt \
  --swing-fit logs/rsl_rl/w1196_humoslope/stage2_run/swing_fit.json \
  --eval-grade 10 --eval-profile ridge --eval-speed .3 --eval-friction .6 \
  --output reports/hs_eval_stage2_10deg --headless --device cuda:0

Repeat 0/5/10/15 degrees, ridge/trough and bank_left/bank_right, .3/.5 m/s,
multiple friction cells and seeds. Use identical cells for V8, Stage I, Stage II.
V8 can be evaluated using --stage 1 and its checkpoint; it is still labeled by
the source hash, not represented as a HumoSlope-trained actor.
Evaluation records the first episode per environment; success is reaching
5.25 m from spawn. Terminal state is retained before auto-reset. Results include
success, mean of trial maximum distances, successful traversal time, true
simulation forward-velocity RMSE, joint RMSE, tilt/yaw RMS, knee torque,
DC clipping fraction and CoT. The latter are simulator diagnostics, not measured
hardware torque or real-world velocity.

Interpretation and remaining experiments
---------------------------------------
Passing smoke tests establishes code integration, not slope capability. Actual
Stage-I training, swing calibration, Stage-II training, ablations and real-robot
validation are still required. Initial grade cap and all weights need validation.
Preserve the original V8 49500 baseline. Do not select a model by reward alone;
also evaluate flat forward/reverse/lateral/turn commands for regression. The
current single-cell automatic evaluator covers longitudinal tracks; full
multi-direction task acceptance and real velocity/video measurement remain
experimental work. The deployed actor cannot anticipate an unseen slope edge.

All executable Python sources are snapshotted and hashed in each output because
git diff alone omits untracked working-tree files. This branch does not modify
existing deployment YAML, robot processes or the running V8 training.

Cloud v1 launch (2026-11-11)
---------------------------
Supervisor: tools/humoslope/pipeline.py. Run:
logs/rsl_rl/w1196_humoslope_v1/2026-11-11_stage_pipeline_seed42
Status/plan/transition/checks are stored in that run; stages have separate logs,
checkpoints and provenance. Both stages use 4096 envs, seed 42, a 100000-iteration
ceiling and save every 100 iterations. Stage I starts with the flat V8 49500 actor;
the actor is trainable, critic/optimizer are fresh. Stage II again transfers only
the selected Stage-I actor and uses the exact associated accepted swing fit.

Stage checks start at >=5000 iterations, then every ~5000 saved iterations. The
supervisor pauses its own Stage-I child during each evaluation and resumes on a
failed cell or fit. Each cell uses 32 episodes, friction .6, held-out ramp length
1.75m, no pushes, and a new seed at the next checkpoint. At command .3 m/s:
flat SR >=.90 / velocity RMSE <=.18; 5 deg >=.80 / <=.20;
10 deg >=.70 / <=.20; 15 deg >=.50 / <=.24. Each non-flat grade tests both ridge
and trough. At .5 m/s: flat >=.90 / <=.22 and 10-deg ridge >=.60 / <=.28.
All cells and finite joint/body diagnostics must pass at two consecutive checks.
These are initial engineering transition criteria, not paper constants or claims
of complete real-world robustness. A failed cell short-circuits that check.

Only then collect 96-env, 6000-step Stage-I calibration with a 40s episode budget
(to avoid censoring slower successful uphill traversals at the 20s train limit).
The existing success, slope coverage and hash checks still apply. No accepted
fit means Stage I continues. A run reaching its iteration ceiling without meeting
criteria stops with stage1_limit_without_transition; it never fills missing fit
coefficients. Stage II is started automatically after accepted calibration.

No robot deployment is automatic. All-direction regression and real-world
acceptance remain separate from this longitudinal Stage-I-to-II gate.

Warm-start correction validated on cloud (2026-11-11)
----------------------------------------------------
A fresh optimizer must not imply a fresh 1e-3 learning rate for the mature V8
actor (source rate 1e-5). The initial attempt lost its gait after one update.
Actor transfer now initializes only the scalar learning rate from the source,
clamped to [1e-5,1e-4], while keeping all optimizer moments and critic weights
fresh. PPO adaptive KL scheduling remains active. The transferred rate is
recorded in provenance and agent.yaml. The rejected startup remains in
reports/humoslope_v1_cloud/startup_rejected_large_lr for comparison.
The probe mode runs a frozen deterministic actor under training resets and domain
randomization without PPO; its results are diagnostic, never calibration input.
