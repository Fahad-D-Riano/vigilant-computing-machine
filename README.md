# Neural Lab: deep representations and active learning in 3D

[neural_network_visualizer.py](./neural_network_visualizer.py) is a standalone
Python app with two controlled experiments. **Depth Lab** asks whether depth
helps when the parameter and optimizer-update budgets are fixed. **Experiment
agent** asks which points a model should label when labels are scarce. **Model**
is the original manual XOR sandbox.

## Run it

Download the `.py` file, open a terminal in its folder, and run:

```shell
python neural_network_visualizer.py
```

Use Python 3.9+ with Tk and a desktop display. No pip packages, data files,
GPU, or network connection are needed. On Windows, `py` also works in place
of `python`. If no window opens, run `python -m tkinter` to check Tk support.
The GitHub file viewer displays the source; run the downloaded file locally.
See [CHANGELOG.md](./CHANGELOG.md) for the version history.

## Depth Lab: can a network untangle two spirals?

Open **Depth Lab** and click **Train both**. The left plot shows the original
coordinates of 64 validation points. The right plot shows the **same points** in
the coordinate system learned by the deep model: each axis is one activation in
its final three-neuron hidden layer. Rotate it by dragging. Point colors are true
classes; a gold ring means the deep model misclassified that point. The green
outline is the actual output layer's decision plane (`dot(w, h) + b = 0`, or 50%
probability), clipped to the hidden layer's activation range. Neither the plane
nor the point positions are fitted by a separate visualization algorithm.
Click a point on the left to follow it in both views: the footer shows its
three hidden activations and predicted probability as training progresses.

| Classifier | Layer widths | Trainable weights + biases |
| --- | --- | ---: |
| Deep | 2 -> 10 -> 10 -> 3 -> 1 | 177 |
| Shallow control | 2 -> 44 -> 1 | 177 |

Both use Xavier initialization, tanh hidden layers, binary cross-entropy
computed from logits, **backpropagation through every layer**, and **Adam with
bias correction**. Each sees the same 128 noisy synthetic training examples in
the same shuffled batches of 16. The default 120 epochs give each model 960
optimizer updates. Equal parameter and update counts do not imply equal
wall-clock time.

The two curves are validation losses. Each model retains its own lowest-loss
validation checkpoint, including epoch zero as a candidate. Only after the
common training budget is exhausted are those weights restored and scored on a
third, independent 64-point **test** split. The plotted points stay on the
validation split even when the final test scores are displayed.

**Reproduce or share the comparison:** click **Save comparison (JSON)** or run:

```shell
python neural_network_visualizer.py --depth-benchmark --seed 7 --epochs 120
```

The report includes the data split sizes, layer shapes, parameter counts,
optimizer settings, update counts, per-epoch validation scores, selected
checkpoints (epoch indices), and final test scores. A mid-run GUI export leaves
`test` null. Use `--epochs` (1 to 500) with or without the benchmark flag.

**Measured results:** on seed 7 the deep model classified **64/64** test points
correctly versus **63/64** for the shallow control. Across seeds
`7, 11, 19, 23, 31` at the default budget the totals were **319/320** versus
**315/320** (three wins and two ties on accuracy). This is evidence for a small
synthetic task, not a claim that deeper networks always win.

**Resume bullet:** Implemented and gradient-checked a deep neural network and
mini-batch Adam optimizer from scratch in Python; visualized its learned 3D
features and benchmarked depth versus width under matched parameter and update
budgets with validation checkpointing and held-out evaluation.

## Experiment agent: a one-minute demo

1. Open **Experiment agent** in the right sidebar. The network starts with four
   labeled corners; the interior of the square is unlabeled. The mission is to
   reach 95% validation accuracy with at most 40 training labels per policy.
2. Click **Next decision** to inspect a single batch, or **Run agent** to let it
   finish. Gold rings mark newly queried points on the **3D Surface**. Their fill
   shows the oracle label; their height shows the model's prediction.
3. On the default seed (`7`), inspect **decision 5**. Its candidate increases
   validation loss from **0.3941 to 0.5629**. The agent discards those weights,
   keeps the labels it paid for, and searches for coverage gaps in the next round.
4. Compare the final test scores and choose **Save evidence (JSON)**. The report
   records the seed, queried coordinates and labels, decisions, candidate and
   incumbent scores, and the random control. Saving mid-run leaves `test` null.
   Switching back to **Model** pauses the mission and restores your manual model.

## What makes it an agent

This is a **rule-based active-learning agent**, not an LLM or a chatbot. It
has a goal, a finite budget, two acquisition actions, and a memory of the
outcome of each experiment:

- **Plan:** start by covering gaps. After a successful round, favor points
  where the model is uncertain. After a rejection or a relative validation-loss
  improvement below 3%, return to coverage. Distance from known and already
  selected points discourages redundant queries within a batch.
- **Act:** acquire up to six new labels from a 128-point pool. Continuous XOR is
  1 when exactly one coordinate is at least 0.5. The acquisition policy sees
  coordinates and predictions, not pool labels.
- **Evaluate:** train a copy of the incumbent on all labels bought so far.
  Promote it only if cross-entropy falls on a separate, fixed 64-point validation
  set. The random policy gets the same initialization, number of labels, epochs,
  shuffle schedule, and checkpoint rule.
- **Stop:** end both runs at the agent's validation goal or label limit. Only
  then score both retained models on the same 64 untouched test points.
  Validation and test labels are evaluator data, not part of the training budget.

The interior data are a seeded, jittered 16-by-16 grid. Each quadrant contributes
32 pool points, 16 validation points, and 16 test points; none of those points
are the four starting corners.

### Reproduce a run without opening a window

```shell
python neural_network_visualizer.py --benchmark --seed 7 --budget 40
```

This prints the same JSON format as the desktop export. The seed fixes the data
split, initial weights, and sampling. The budget can be 4 to 132 inclusive.
Omit `--benchmark` to open the desktop app with the same mission settings.

**Measured example:** with seed 7 and 40 labels per policy, the agent classified
**59/64** test points correctly versus **57/64** for random sampling. This is
a small synthetic benchmark, not evidence that the policy is generally better:
across seeds `7, 11, 19, 23, 31` at that budget, it won once, tied once, and
lost three times on test accuracy. The decision trace makes those losses as
inspectable as the win.

**Resume bullet:** Built a reproducible, budget-aware active-learning agent in
Python that selects its own training examples, rejects model updates that fail
validation, and visualizes each decision in 3D against an equal-budget baseline.

## XOR views

Switch views with the buttons above the main canvas. All three are drawn with
plain Tk, using a small perspective projection written for this demo.

- **3D Network**: glowing spheres in three layers. Hidden neurons form a ring
  around the signal path, and the scene sways gently.
- **3D Surface**: the output probability over every (A, B) input as a mesh.
  Pink is a prediction of 0 and cyan is a prediction of 1. Numbered markers
  hover at each target; the dashed stem is the gap, green once the prediction is
  on the right side, amber otherwise.
- **2D Network**: a flat diagram of the same network.

In the 3D views, drag to rotate, scroll to zoom, and double-click to reset the
camera. Untick **Auto-rotate** to hold the camera still.

## Manual mode

1. In **Model**, select **0, 1** and click **Step**. An epoch trains on all four input pairs
   once; the diagram shows the selected pair's forward pass, with dots flowing
   along the connections.
2. Click **Train** and watch the weights, activations, loss curve, and decision
   map change. In **3D Surface**, the surface rises where the answer is 1.
   Click **Pause**, then select each pair to compare predictions without
   changing the weights.
3. Read **P(1)** as the network's estimated probability that the answer is 1.
   At 50% or above it predicts 1. Cyan connections are positive, pink ones are
   negative, and thicker lines indicate larger weights.
4. Use **Speed** (epochs per tick) and **Learning rate** to change how fast it
   trains. **Reset** pauses and restores the same initial weights.

Only the `.py` file is needed to run or upload the demo. To run the included
checks from this folder:

```shell
python -m unittest -v test_neural_network_visualizer
```

Tests check numerical gradients across layers, Adam updates, the learned readout
plane, spiral learning, paired checkpoint selection, XOR learning, label
accounting, and holdout isolation. GUI checks exercise the views and switching
between labs without mixing their training state; they skip when Tk is
installed but no display is available.

## Development timeline

This project was built iteratively in a single working session on
2026-12-15 with an AI coding assistant (GitHub Copilot). The order of work
below is the actual order; the [changelog](./CHANGELOG.md) has the details.

1. **XOR visualizer (0.1.0):** a Tkinter app where a 2-3-1 network learns XOR
   by backpropagation. Three tests passed at this point.
2. **Visual redesign (0.2.0):** dark dashboard, animated signal pulses, decision
   map, loss chart, and speed and learning-rate sliders.
3. **3D views (0.3.0):** a hand-written perspective projection for the 3D
   Network and 3D Surface views, plus camera controls. 8 tests.
4. **Experiment agent (0.4.0):** budgeted active learning against a random
   baseline, with sealed test data, JSON export, and a headless benchmark
   (14 tests).
5. **Bug fix (0.4.1):** the app failed on Python 3.9 because of a type-hint
   syntax error. This was reproduced on 3.9.6, fixed, and rechecked on 3.9 and 3.13.
6. **Depth Lab (0.5.0):** a multi-layer network with numerically verified
   backpropagation and Adam, a matched-budget depth-versus-width comparison, and
   a 3D view of learned features (21 tests).

## Roadmap (planned, not implemented)

- Run the depth comparison across more seeds and report confidence intervals.
- Add more datasets, such as concentric circles and two moons.
- Compare optimizers (SGD with momentum versus Adam) under the same budget.
- Add dropout and weight decay, and show their effect on the validation curve.
- Add a learned acquisition strategy to the active-learning agent.

