# Neural Lab: an active-learning agent in 3D

[neural_network_visualizer.py](./neural_network_visualizer.py) is a standalone
Python experiment: **if labels cost money, which example should a network ask
about next?** A local agent buys labels from a simulated oracle, trains a
challenger, and uses validation results to decide what to try next. A random
sampler runs alongside it with the same budget. The 3D surface shows what the
retained network predicts, not what the oracle knows.

## Run it

Download the `.py` file, open a terminal in its folder, and run:

```shell
python neural_network_visualizer.py
```

Use Python 3.9+ with Tk and a desktop display. No pip packages, data files,
GPU, or network connection are needed. On Windows, `py` also works in place
of `python`. If no window opens, run `python -m tkinter` to check Tk support.
The GitHub file viewer displays the source; run the downloaded file locally.

## A one-minute demo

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

## Views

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

Tests check XOR learning, label accounting, checkpoint rollback, reproducible
traces, and that changing test labels cannot influence planning or stopping.
The GUI checks cover the views, controls, and switching between manual and agent
models; they skip when Tk is installed but no display is available.
