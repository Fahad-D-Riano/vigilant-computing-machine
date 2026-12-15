# Changelog

All notable changes to Neural Lab are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). The project began as a single
script, so versions are assigned retroactively to each milestone.

## [Unreleased]

### Added

- Depth Lab can run depth, optimizer, or regularization comparisons on noisy
  spirals, concentric circles, and two moons. The original spiral and adaptive
  XOR experiments remain the defaults.
- SGD with momentum versus Adam under matching initialization, learning rate,
  mini-batches, and update counts. The regularization comparison plots four
  validation curves: plain Adam, dropout, decoupled weight decay, and both.
- `--depth-study` runs paired trials across consecutive seeds and emits per-seed
  held-out scores plus bootstrap confidence intervals. The
  [20-seed report](./depth_study_20_seeds.json) contains 60 paired trials.
- Opt-in learned acquisition: an online logistic model learns where the
  classifier makes mistakes from purchased labels. The journal and JSON make
  its pre-query estimates and observed mistakes inspectable.

### Results

- At the default 120 epochs, deep minus shallow mean test accuracy was +1.172
  percentage points on spirals, +0.078 on circles, and +0.625 on moons. Only
  the circle interval included zero; the [README](./README.md) gives all bounds
  and limitations.

## [0.5.0] - 2026-12-04

### Added

- **Depth Lab**, a controlled comparison of a deep network (`2 -> 10 -> 10 -> 3 -> 1`)
  and a shallow one (`2 -> 44 -> 1`) on a noisy two-spiral task. Both have
  177 trainable parameters and receive identical mini-batches for the same number of
  optimizer updates (960 by default).
- `DenseNetwork`: a multi-layer tanh network with Xavier initialization,
  logit-based binary cross-entropy, backpropagation through every layer, and
  mini-batch Adam with bias correction.
- Three-way data split for the spirals: train, validation, and a test set that
  stays sealed until training ends. Each model restores its own best-validation
  checkpoint before the test score is computed.
- Interactive 3D representation view: the left panel shows 64 validation points
  in their original coordinates, and the right panel shows the same points as the
  deep model's last hidden-layer activations. A green outline marks the output
  layer's real 50% decision plane, and gold rings mark misclassified points.
- Click a point to follow it in both views; the footer shows its hidden
  activations and predicted probability as training continues.
- Side-by-side validation-loss chart for both models and a **Save comparison
  (JSON)** export.
- `--depth-benchmark` command-line mode and `--epochs` (1 to 500) to reproduce
  the comparison without opening a window.
- Tests for numerical gradient agreement across all weights and biases, Adam
  momentum, identical batch order, matched budgets, checkpoint selection, test-set
  isolation, the decision-plane geometry, and the Depth Lab interface.

### Changed

- The window title, header text, and README now describe the three labs: Model,
  Experiment agent, and Depth Lab.
- The loss chart renderer is shared, so it can draw one or two curves.
- The JSON export button chooses its report from the active lab.
- `--seed` now applies to every mode. `--budget` and `--epochs` are rejected
  when used with the other lab's benchmark.

### Results

- Default 120-epoch budget, seed 7: the deep model classified 64/64 test points
  correctly and the shallow model 63/64.
- Across seeds 7, 11, 19, 23, and 31: 319/320 versus 315/320 (three deep wins,
  two ties). This is one small synthetic task, not a general claim about depth.

## [0.4.1] - 2026-12-03

### Fixed

- The app crashed on startup under Python 3.9 with `TypeError: unsupported operand type(s) for |`. Type hints are now deferred with
  `from __future__ import annotations`.

### Changed

- Minimum supported Python is now 3.9 (previously documented as 3.10).

## [0.4.0] - 2026-12-02

### Added

- **Experiment agent**, a rule-based active-learning agent that spends a fixed
  label budget (40 by default) on a continuous XOR task. Each round it chooses
  between *coverage* and *uncertainty* queries, trains a challenger copy of the
  model, and keeps it only if validation loss improves.
- An equal-budget random-sampling control with the same initial weights, epochs,
  shuffle schedule, and checkpoint rule.
- Separate seeded pool, validation, and test splits. Test labels are scored only
  after a run stops and cannot influence planning, checkpoints, or stopping.
- A decision journal and label-budget progress bar, plus 3D markers for acquired
  labels with the latest batch ringed in gold.
- **Save evidence (JSON)** export and a `--benchmark` command-line mode with
  `--seed` and `--budget` options for headless, reproducible runs.
- Tests for label accounting, rollback after a rejected experiment, seed replay,
  and holdout isolation.

### Changed

- The sidebar is now tabbed (Model and Experiment agent). Switching tabs pauses
  any running loop and restores the manual model exactly where it stopped.
- Charts and sliders resize with the window, and still fit at the 1040x660
  minimum size.
- `XorNetwork.train_epoch` and `metrics` accept any set of labeled samples, and
  `XorNetwork` accepts a seed.

### Results

- Seed 7, 40 labels per policy: the agent classified 59/64 test points correctly
  versus 57/64 for random sampling. Across five seeds it won once, tied once, and
  lost three times, so the benchmark does not claim the policy is generally better.

## [0.3.0] - 2026-11-25

### Added

- **3D Network** view: shaded spheres in three layers, with the hidden neurons in
  a ring and signal pulses flowing along the connections.
- **3D Surface** view: the model's output probability over every input pair as
  a mesh, with numbered target markers and dashed error stems.
- Drag to rotate, scroll to zoom, double-click to reset the camera, and an
  auto-rotate toggle. The 3D scene is a small perspective projection drawn
  back to front with plain Tk.
- The original flat diagram remains available as **2D Network**.

### Changed

- Wider input spacing, softer perspective, and slightly smaller spheres so the
  input neurons do not overlap at common camera angles.
- The README documents the views and camera controls.

## [0.2.0] - 2026-11-21

### Changed

- Redesigned the interface as a dark, modern dashboard with glowing neurons,
  cyan for positive and pink for negative connections, and animated signal pulses.
- Added Epoch, Loss, and Accuracy readouts, a live decision map, and a
  loss-over-time chart.
- Added Speed and Learning rate sliders, with the learning rate applied to the
  next epoch.
- Raised the hidden layer from three to four neurons.
- Button text is now Train, Pause, Step, and Reset.

## [0.1.0] - 2026-11-15

### Added

- First release: a standalone Tkinter app in which a small neural network (two
  inputs, three tanh hidden neurons, one sigmoid output) learns XOR by
  backpropagation and cross-entropy loss.
- Controls to choose an input pair, train, pause, step one epoch, and reset.
- Tests that check all four XOR predictions and the training controls.
- README with run instructions.
