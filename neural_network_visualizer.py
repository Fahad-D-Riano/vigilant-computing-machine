"""Neural Lab: visual experiments in active learning and deep representation learning."""

from __future__ import annotations

import argparse
import json
import tkinter as tk
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import atan2, cos, exp, hypot, isfinite, log, log1p, pi, sin, sqrt, tanh
from operator import mul
from pathlib import Path
from random import Random
from statistics import fmean
from tkinter import font as tkfont
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import Callable, Literal, NamedTuple


Point = tuple[float, float]
Point3D = tuple[float, float, float]
Sample = tuple[float, float, int]
Weights = list[list[list[float]]]
Lab = Literal["model", "agent", "depth"]
DrawPart = tuple[float, Callable[..., None], tuple[object, ...]]
SAMPLES = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))
LEARNING_RATE = 0.25
HIDDEN_NEURONS = 4
DEFAULT_BUDGET = 40
POOL_PER_QUADRANT = 32
BATCH_SIZE = 6
WARMUP_EPOCHS = 32
TRIAL_EPOCHS = 24
VALIDATION_GOAL = 0.95
MANUAL_HINT = "Explore an input pair, open Experiment agent to acquire labels, or compare models in Depth Lab."
DEPTH_HINT = "Click a raw point to inspect it in both views. Pink: class 0. Cyan: class 1. Gold ring: incorrect prediction."
RAW_PANEL_FRACTION = 0.34
DEFAULT_DEPTH_EPOCHS = 120
MINIBATCH = 16
MODEL_RATE = 0.01
ADAM_BETAS = (0.9, 0.999)
ADAM_EPSILON = 1e-8
SGD_MOMENTUM = 0.9
DEFAULT_STUDY_SEEDS = 20
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 314159
DEPTH_SHAPES: dict[str, tuple[int, ...]] = {"deep": (2, 10, 10, 3, 1), "shallow": (2, 44, 1)}
DATASETS = {"spirals": "Spirals", "circles": "Concentric circles", "moons": "Two moons"}
COMPARISONS = {"depth": "Depth vs width", "optimizer": "Optimizer", "regularization": "Regularization"}
ACQUISITIONS = {"adaptive": "Adaptive rules", "learned": "Learned mistake predictor"}
MODEL_NAMES = {"deep": "Deep", "shallow": "Shallow", "adam": "Adam", "momentum": "SGD+momentum",
               "plain": "Plain", "dropout": "Dropout", "decay": "Decay", "both": "Both"}

BG = "#080b14"
PANEL = "#111827"
PANEL_HI = "#1b2438"
BORDER = "#26324d"
NEUTRAL = "#1a2238"
TEXT = "#e8eefc"
MUTED = "#8793b0"
CYAN = "#22d3ee"
PINK = "#f472b6"
AMBER = "#fbbf24"
GREEN = "#34d399"
ON_ACCENT = "#04121a"
CURVE_COLORS = (CYAN, AMBER, GREEN, PINK)

FONT_CANDIDATES = ("Segoe UI Variable Display", "Segoe UI", "SF Pro Display", "Helvetica Neue", "Inter", "Ubuntu", "DejaVu Sans")

HEAT_CELLS = 20
HEAT_SIZE = 240
HEAT_LOW, HEAT_HIGH = -0.25, 1.25
LOSS_WIDTH, LOSS_HEIGHT = 240, 120
FRAME_MS = 33

CAMERA_DISTANCE = 8.5
DEFAULT_CAMERA = (-0.5, 0.35, 1.0)
SWAY_SPEED = 0.0075
DEFAULT_VIEW = "network3d"
VIEWS = (("network3d", "3D Network"), ("surface", "3D Surface"), ("network2d", "2D Network"))
INPUT_POSITIONS = ((-1.7, 0.0, -0.8), (-1.7, 0.0, 0.8))
OUTPUT_POSITION = (1.7, 0.0, 0.0)
LAYER_X = (-1.7, 0.0, 1.7)
HIDDEN_RING = 0.85
SURFACE_POINTS = 16
SURFACE_SPAN = 2.4
SURFACE_RELIEF = 1.6
MARKER_RELIEF = 1.9


class Projected(NamedTuple):
    x: float
    y: float
    px: float  # pixels per world unit at this depth
    depth: float  # larger is farther from the camera


def mix(start: str, end: str, amount: float) -> str:
    """Blend two #rrggbb colours; amount 0 gives start and 1 gives end."""
    amount = max(0.0, min(1.0, amount))
    a = [int(start[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(end[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * amount):02x}" for x, y in zip(a, b))


def signed_color(value: float, base: str = BORDER) -> str:
    """Cyan for positive values, pink for negative ones, fading to base at zero."""
    return mix(base, CYAN if value >= 0 else PINK, abs(value))


class XorNetwork:
    """Two inputs, tanh hidden neurons, and one sigmoid output."""

    def __init__(self, hidden_neurons: int = HIDDEN_NEURONS, *, seed: int = 7) -> None:
        rng = Random(seed)
        self.hidden_weights = [[rng.uniform(-1, 1) for _ in range(2)] for _ in range(hidden_neurons)]
        self.hidden_biases = [0.0] * hidden_neurons
        self.output_weights = [rng.uniform(-1, 1) for _ in range(hidden_neurons)]
        self.output_bias = 0.0
        self.learning_rate = LEARNING_RATE
        self.epoch = 0
        self.loss_history: list[float] = []

    def forward(self, a: float, b: float) -> tuple[list[float], float]:
        hidden = [
            tanh(wa * a + wb * b + bias)
            for (wa, wb), bias in zip(self.hidden_weights, self.hidden_biases)
        ]
        score = sum(w * h for w, h in zip(self.output_weights, hidden)) + self.output_bias
        return hidden, 1.0 / (1.0 + exp(-score))

    def train_epoch(self, samples: Sequence[Sample] = SAMPLES) -> None:
        """Learn from each example once using backpropagation and cross-entropy loss."""
        if not samples:
            raise ValueError("An epoch needs at least one labeled example.")
        rate = self.learning_rate
        for a, b, target in samples:
            hidden, probability = self.forward(a, b)
            output_delta = target - probability
            for j, activation in enumerate(hidden):
                # Propagate through the old output weight before updating it.
                hidden_delta = output_delta * self.output_weights[j] * (1 - activation**2)
                self.hidden_weights[j][0] += rate * hidden_delta * a
                self.hidden_weights[j][1] += rate * hidden_delta * b
                self.hidden_biases[j] += rate * hidden_delta
                self.output_weights[j] += rate * output_delta * activation
            self.output_bias += rate * output_delta
        self.epoch += 1
        self.loss_history.append(self.metrics(samples)[0])

    def metrics(self, samples: Sequence[Sample] = SAMPLES) -> tuple[float, int]:
        if not samples:
            raise ValueError("Evaluation needs at least one labeled example.")
        loss, correct = 0.0, 0
        for a, b, target in samples:
            _, probability = self.forward(a, b)
            target_probability = probability if target else 1 - probability
            loss -= log(max(target_probability, 1e-15))
            correct += int(probability >= 0.5) == target
        return loss / len(samples), correct


def label_point(point: Point) -> Sample:
    a, b = point
    return a, b, int((a >= 0.5) != (b >= 0.5))


@dataclass(frozen=True)
class MissionData:
    pool: tuple[Point, ...]
    validation: tuple[Sample, ...]
    test: tuple[Sample, ...]

    @classmethod
    def generate(cls, seed: int) -> "MissionData":
        rng = Random(seed)
        pool: list[Point] = []
        validation: list[Sample] = []
        test: list[Sample] = []
        for x in (0, 8):
            for y in (0, 8):
                quadrant = [
                    ((x + i + rng.uniform(0.1, 0.9)) / 16, (y + j + rng.uniform(0.1, 0.9)) / 16)
                    for i in range(8) for j in range(8)
                ]
                rng.shuffle(quadrant)
                middle = (POOL_PER_QUADRANT + len(quadrant)) // 2
                pool.extend(quadrant[:POOL_PER_QUADRANT])
                validation.extend(map(label_point, quadrant[POOL_PER_QUADRANT:middle]))
                test.extend(map(label_point, quadrant[middle:]))
        return cls(tuple(pool), tuple(validation), tuple(test))


@dataclass(frozen=True)
class Score:
    loss: float
    correct: int
    total: int

    @classmethod
    def measure(cls, model: XorNetwork | DenseNetwork, samples: Sequence[Sample]) -> "Score":
        loss, correct = model.metrics(samples)
        return cls(loss, correct, len(samples))

    @property
    def accuracy(self) -> float:
        return self.correct / self.total


@dataclass(frozen=True)
class Trial:
    queries: tuple[Sample, ...]
    before: Score
    candidate: Score
    accepted: bool


@dataclass(frozen=True)
class QueryContext:
    features: tuple[float, ...]
    predicted_label: int
    predicted_error: float


@dataclass(frozen=True)
class QueryFeedback:
    predicted_error: float
    mistake: bool


class MistakeRanker:
    """Online logistic regression on mistakes observed when previously selected labels were bought."""

    feature_names = ("bias", "uncertainty", "signed_probability", "distance", "x", "y")
    learning_rate = 0.4

    def __init__(self) -> None:
        self.weights = [0.0] * len(self.feature_names)
        self.observations = 0

    def describe(self, point: Point, probability: float, distance: float) -> QueryContext:
        signed = 2 * probability - 1
        features = (1.0, 1 - abs(signed), signed, min(1.0, 2 * distance), 2 * point[0] - 1, 2 * point[1] - 1)
        return QueryContext(features, int(probability >= 0.5), sigmoid(sum(map(mul, self.weights, features))))

    def observe(self, context: QueryContext, mistake: bool) -> None:
        residual = int(mistake) - sigmoid(sum(map(mul, self.weights, context.features)))
        for i, feature in enumerate(context.features):
            self.weights[i] += self.learning_rate * residual * feature
        self.observations += 1


@dataclass(frozen=True)
class Decision:
    number: int
    policy: str
    reason: str
    labels_used: int
    agent: Trial
    baseline: Trial
    feedback: tuple[QueryFeedback, ...] = ()


class ExperimentTrack:
    """Same fitting and checkpoint rule for both acquisition policies."""

    def __init__(self, model: XorNetwork, data: MissionData) -> None:
        self.model = model
        self.pool = list(data.pool)
        self.labels: list[Sample] = list(SAMPLES)
        self.validation = data.validation
        self.score = Score.measure(model, self.validation)

    def challenge(self, points: Sequence[Point], shuffle_seed: int) -> Trial:
        queries = tuple(map(label_point, points))
        for point in points:
            self.pool.remove(point)
        self.labels.extend(queries)
        candidate = deepcopy(self.model)
        order = self.labels.copy()
        rng = Random(shuffle_seed)
        for _ in range(TRIAL_EPOCHS):
            rng.shuffle(order)
            candidate.train_epoch(order)
        before, after = self.score, Score.measure(candidate, self.validation)
        accepted = after.loss < before.loss
        if accepted:
            self.model, self.score = candidate, after
        return Trial(queries, before, after, accepted)


def check_budget(budget: int) -> None:
    minimum = len(SAMPLES)
    maximum = minimum + 4 * POOL_PER_QUADRANT
    if not minimum <= budget <= maximum:
        raise ValueError(f"Label budget must be between {minimum} and {maximum}, including the four known corners.")


class ExperimentAgent:
    """Choose labels, test a challenger, and use validation feedback to plan the next round."""

    def __init__(self, seed: int = 7, budget: int = DEFAULT_BUDGET, acquisition: str = "adaptive") -> None:
        check_budget(budget)
        if acquisition not in ACQUISITIONS:
            raise ValueError(f"Unknown acquisition strategy: {acquisition}")
        self.seed, self.budget = seed, budget
        self.acquisition = acquisition
        self.ranker = MistakeRanker() if acquisition == "learned" else None
        self.data = MissionData.generate(seed)
        initial = XorNetwork(seed=seed)
        for _ in range(WARMUP_EPOCHS):
            initial.train_epoch()
        self.agent = ExperimentTrack(initial, self.data)
        self.baseline = ExperimentTrack(deepcopy(initial), self.data)
        self._random = Random(f"random-acquisition:{seed}")
        self.decisions: list[Decision] = []
        self.stop_reason: str | None = None
        self.test_scores: dict[str, Score] | None = None
        self._check_stop()

    def _plan(self) -> tuple[str, str]:
        if not self.decisions:
            return "coverage", "Only the four corners are labeled. Query points far from known examples."
        if self.ranker is not None:
            return "learned", (f"Rank predicted mistakes using {self.ranker.observations} previous query outcomes. "
                               "Reserve one coverage pick in batches of two or more.")
        last = self.decisions[-1].agent
        gain = (last.before.loss - last.candidate.loss) / last.before.loss if last.before.loss else 0.0
        if not last.accepted:
            return "coverage", "The last challenger did not improve validation loss. Search uncovered regions."
        if gain < 0.03:
            return "coverage", f"Validation loss improved by only {gain:.1%}. Look for gaps in coverage."
        return "uncertainty", f"Validation loss fell by {gain:.1%}. Probe uncertain predictions near P(1) = 0.5."

    def _select(self, policy: str, count: int) -> tuple[list[Point], list[QueryContext]]:
        def distance(p: Point, q: Point) -> float:
            return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2

        known = [(a, b) for a, b, _ in self.agent.labels]
        nearest = {p: min(distance(p, q) for q in known) for p in self.agent.pool}
        weights: dict[Point, float] = {}
        contexts: dict[Point, QueryContext] = {}
        if self.ranker is not None:
            for p, squared_distance in nearest.items():
                probability = self.agent.model.forward(*p)[1]
                contexts[p] = self.ranker.describe(p, probability, sqrt(squared_distance))
        if policy == "uncertainty":
            for p in nearest:
                probability = self.agent.model.forward(*p)[1]
                uncertainty = 1 - abs(2 * probability - 1)
                weights[p] = 0.1 + uncertainty**4
        chosen: list[Point] = []
        for i in range(count):
            if policy == "learned":
                if count > 1 and i == count - 1:
                    point = max(nearest, key=nearest.__getitem__)
                else:
                    point = max(nearest, key=lambda p: contexts[p].predicted_error *
                                (0.6 + 0.4 * min(1.0, 2 * sqrt(nearest[p]))))
            else:
                point = max(nearest, key=lambda p: nearest[p] ** 0.5 * weights.get(p, 1.0))
            chosen.append(point)
            del nearest[point]
            for p in nearest:
                nearest[p] = min(nearest[p], distance(p, point))
        return chosen, [contexts[p] for p in chosen] if contexts else []

    def step(self) -> Decision:
        if self.stop_reason is not None:
            raise RuntimeError(f"Mission already finished: {self.stop_reason}.")
        count = min(BATCH_SIZE, self.budget - len(self.agent.labels))
        policy, reason = self._plan()
        number = len(self.decisions) + 1
        shuffle_seed = self.seed + number
        points, contexts = self._select(policy, count)
        trial = self.agent.challenge(points, shuffle_seed)
        control = self.baseline.challenge(self._random.sample(self.baseline.pool, count), shuffle_seed)
        feedback: list[QueryFeedback] = []
        if self.ranker is not None:
            for context, (_, _, target) in zip(contexts, trial.queries):
                mistake = context.predicted_label != target
                self.ranker.observe(context, mistake)
                feedback.append(QueryFeedback(context.predicted_error, mistake))
        decision = Decision(number, policy, reason, len(self.agent.labels), trial, control, tuple(feedback))
        self.decisions.append(decision)
        self._check_stop()
        return decision

    def _check_stop(self) -> None:
        if self.agent.score.accuracy >= VALIDATION_GOAL:
            self.stop_reason = "Validation goal reached"
        elif len(self.agent.labels) == self.budget:
            self.stop_reason = "Label budget exhausted"
        if self.stop_reason is not None:
            self.test_scores = {
                name: Score.measure(track.model, self.data.test)
                for name, track in (("agent", self.agent), ("random", self.baseline))
            }

    def report(self) -> dict[str, object]:
        return {
            "benchmark": "continuous-xor-active-learning-v1", "seed": self.seed, "acquisition": self.acquisition,
            "ranker": ({"observations": self.ranker.observations, "learning_rate": self.ranker.learning_rate,
                        "weights": dict(zip(self.ranker.feature_names, self.ranker.weights))} if self.ranker else None),
            "label_budget": self.budget, "labels_used": len(self.agent.labels), "stop_reason": self.stop_reason,
            "validation_accuracy_goal": VALIDATION_GOAL, "batch_size": BATCH_SIZE,
            "warmup_epochs": WARMUP_EPOCHS, "epochs_per_trial": TRIAL_EPOCHS,
            "split_sizes": {"pool": len(self.data.pool), "validation": len(self.data.validation), "test": len(self.data.test)},
            "initial_labels": SAMPLES,
            "decisions": [asdict(d) for d in self.decisions],
            "validation": {"agent": asdict(self.agent.score), "random": asdict(self.baseline.score)},
            "test": {k: asdict(v) for k, v in self.test_scores.items()} if self.test_scores is not None else None,
        }

    def report_json(self) -> str:
        return encode_report(self.report())


def encode_report(report: dict[str, object]) -> str:
    return json.dumps(report, indent=2, allow_nan=False)


@dataclass(frozen=True)
class ClassificationData:
    train: tuple[Sample, ...]
    validation: tuple[Sample, ...]
    test: tuple[Sample, ...]

    @classmethod
    def generate(cls, seed: int, dataset: str = "spirals") -> ClassificationData:
        if dataset not in DATASETS:
            raise ValueError(f"Unknown dataset: {dataset}")

        def split(name: str, per_class: int) -> tuple[Sample, ...]:
            rng = Random(f"{dataset}:{seed}:{name}")
            points: list[Sample] = []
            for label in (0, 1):
                for i in range(per_class):
                    t = (i + rng.random()) / per_class
                    if dataset == "spirals":
                        r = 0.12 + 0.88 * t
                        angle = 1.7 * pi * t + label * pi + rng.gauss(0, 0.10)
                        x, y, noise = r * cos(angle), r * sin(angle), 0.015
                    elif dataset == "circles":
                        r = 0.42 if label == 0 else 0.88
                        x, y, noise = r * cos(2 * pi * t), r * sin(2 * pi * t), 0.055
                    else:
                        x, y = cos(pi * t), sin(pi * t)
                        if label:
                            x, y = 1 - x, 0.5 - y
                        x, y, noise = (x - 0.5) * 0.63, (y - 0.25) * 0.63, 0.05
                    points.append((x + rng.gauss(0, noise), y + rng.gauss(0, noise), label))
            rng.shuffle(points)
            return tuple(points)

        return cls(split("train", 64), split("validation", 32), split("test", 32))


SpiralData = ClassificationData  # Existing callers without a dataset argument still get spirals.


def sigmoid(logit: float) -> float:
    e = exp(-abs(logit))
    return (1 if logit >= 0 else e) / (1 + e)


@dataclass(frozen=True)
class TrainingSettings:
    optimizer: str = "adam"
    dropout: float = 0.0
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        if self.optimizer not in ("adam", "momentum"):
            raise ValueError(f"Unknown optimizer: {self.optimizer}")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout probability must be in [0, 1).")
        if not isfinite(self.weight_decay) or not 0 <= MODEL_RATE * self.weight_decay <= 1:
            raise ValueError("Weight decay must produce a finite shrink factor between zero and one.")

    def optimizer_report(self) -> dict[str, object]:
        common: dict[str, object] = {"learning_rate": MODEL_RATE, "batch_size": MINIBATCH}
        if self.optimizer == "momentum":
            return {**common, "name": "SGD with momentum", "momentum": SGD_MOMENTUM}
        return {**common, "name": "AdamW" if self.weight_decay else "Adam",
                "betas": ADAM_BETAS, "epsilon": ADAM_EPSILON}


MODEL_SPECS: dict[str, tuple[tuple[int, ...], TrainingSettings]] = {
    "deep": (DEPTH_SHAPES["deep"], TrainingSettings()),
    "shallow": (DEPTH_SHAPES["shallow"], TrainingSettings()),
    "momentum": (DEPTH_SHAPES["deep"], TrainingSettings("momentum")),
    "dropout": (DEPTH_SHAPES["deep"], TrainingSettings(dropout=0.15)),
    "decay": (DEPTH_SHAPES["deep"], TrainingSettings(weight_decay=0.02)),
    "both": (DEPTH_SHAPES["deep"], TrainingSettings(dropout=0.15, weight_decay=0.02)),
}
MODEL_SPECS["adam"] = MODEL_SPECS["plain"] = MODEL_SPECS["deep"]
STUDY_ARMS: dict[str, tuple[str, ...]] = {"depth": ("deep", "shallow"), "optimizer": ("adam", "momentum"),
                                         "regularization": ("plain", "dropout", "decay", "both")}


class DenseNetwork:
    """Tanh MLP with a linear output logit. The last entry in each neuron's row is its bias."""

    def __init__(self, widths: Sequence[int], seed: int, settings: TrainingSettings = TrainingSettings()) -> None:
        if len(widths) < 2 or widths[0] != 2 or widths[-1] != 1 or min(widths) < 1:
            raise ValueError("A classifier needs two inputs, positive layer widths, and one output.")
        self.widths = tuple(widths)
        self.settings = settings
        self.mask_rng = Random(f"dropout:{seed}")
        self.weights: Weights = []
        rng = Random(seed)
        for fan_in, fan_out in zip(widths, widths[1:]):
            limit = sqrt(6 / (fan_in + fan_out))
            self.weights.append([[rng.uniform(-limit, limit) for _ in range(fan_in)] + [0.0] for _ in range(fan_out)])
        self.first_moment = self._zeros()
        self.second_moment = self._zeros() if settings.optimizer == "adam" else []
        self.updates = 0

    def _zeros(self) -> Weights:
        return [[[0.0] * len(row) for row in layer] for layer in self.weights]

    @property
    def parameter_count(self) -> int:
        return sum(len(row) for layer in self.weights for row in layer)

    def configuration(self) -> dict[str, object]:
        return {"layers": self.widths, "parameters": self.parameter_count, "optimizer": self.settings.optimizer_report(),
                "dropout": self.settings.dropout, "weight_decay": self.settings.weight_decay}

    def activations(self, x: float, y: float) -> list[list[float]]:
        return self._forward(x, y, None)

    def _forward(self, x: float, y: float, slopes: list[list[float]] | None) -> list[list[float]]:
        states = [[x, y]]
        for layer in self.weights[:-1]:
            inputs = states[-1]
            hidden = [tanh(row[-1] + sum(map(mul, row, inputs))) for row in layer]
            if slopes is not None:
                # Cache the derivative from the very same mask used in this forward pass.
                p = self.settings.dropout
                keep_scale = 1 / (1 - p)
                mask = [0.0 if self.mask_rng.random() < p else keep_scale for _ in hidden]
                slopes.append([scale * (1 - h*h) for h, scale in zip(hidden, mask)])
                hidden = [h * scale for h, scale in zip(hidden, mask)]
            states.append(hidden)
        output = self.weights[-1][0]
        states.append([output[-1] + sum(map(mul, output, states[-1]))])
        return states

    def metrics(self, samples: Sequence[Sample]) -> tuple[float, int]:
        if not samples:
            raise ValueError("Evaluation needs at least one labeled example.")
        loss, correct = 0.0, 0
        for x, y, target in samples:
            logit = self.activations(x, y)[-1][0]
            loss += max(logit, 0) - target * logit + log1p(exp(-abs(logit)))
            correct += int(logit >= 0) == target
        return loss / len(samples), correct

    def gradients(self, batch: Sequence[Sample]) -> Weights:
        """Derivative of mean binary cross-entropy, backpropagated through every layer."""
        if not batch:
            raise ValueError("A mini-batch cannot be empty.")
        gradients = self._zeros()
        for x, y, target in batch:
            slopes: list[list[float]] = []
            states = self._forward(x, y, slopes if self.settings.dropout else None)
            delta = [(sigmoid(states[-1][0]) - target) / len(batch)]
            for layer in reversed(range(len(self.weights))):
                inputs = states[layer]
                upstream = [0.0] * len(inputs) if layer else None
                for row, grad, d in zip(self.weights[layer], gradients[layer], delta):
                    grad[-1] += d
                    for j, value in enumerate(inputs):
                        grad[j] += d * value
                        if upstream is not None:
                            upstream[j] += d * row[j]
                if upstream is not None:
                    if slopes:
                        delta = [d * slope for d, slope in zip(upstream, slopes[layer - 1])]
                    else:
                        delta = [d * (1 - value * value) for d, value in zip(upstream, inputs)]
        return gradients

    def train_batch(self, batch: Sequence[Sample]) -> None:
        gradients = self.gradients(batch)
        self.updates += 1
        if self.settings.weight_decay:
            shrink = 1 - MODEL_RATE * self.settings.weight_decay
            for layer in self.weights:
                for row in layer:
                    for j in range(len(row) - 1):
                        row[j] *= shrink
        if self.settings.optimizer == "momentum":
            for layer, grads, velocity in zip(self.weights, gradients, self.first_moment):
                for row, grad, v in zip(layer, grads, velocity):
                    for j, g in enumerate(grad):
                        v[j] = SGD_MOMENTUM * v[j] + g
                        row[j] -= MODEL_RATE * v[j]
            return
        b1, b2 = ADAM_BETAS
        c1, c2 = 1 - b1**self.updates, 1 - b2**self.updates
        for layer, grads, first, second in zip(self.weights, gradients, self.first_moment, self.second_moment):
            for row, grad, m, v in zip(layer, grads, first, second):
                for j, g in enumerate(grad):
                    m[j] = b1 * m[j] + (1 - b1) * g
                    v[j] = b2 * v[j] + (1 - b2) * g * g
                    row[j] -= MODEL_RATE * (m[j] / c1) / (sqrt(v[j] / c2) + ADAM_EPSILON)


class DepthTrack:
    def __init__(self, model: DenseNetwork, validation: Sequence[Sample]) -> None:
        self.model = model
        self.history = [Score.measure(model, validation)]
        self.best_epoch = 0
        self.best_weights = deepcopy(model.weights)

    def validate(self, validation: Sequence[Sample]) -> None:
        score = Score.measure(self.model, validation)
        if score.loss < self.history[self.best_epoch].loss:
            self.best_epoch = len(self.history)
            self.best_weights = deepcopy(self.model.weights)
        self.history.append(score)

    def finish(self, test: Sequence[Sample]) -> Score:
        self.model.weights = deepcopy(self.best_weights)
        return Score.measure(self.model, test)


class Embedding(NamedTuple):
    raw: Point
    hidden: Point3D
    target: int
    logit: float

    @property
    def prediction(self) -> int:
        return int(self.logit >= 0)


def check_epochs(epochs: int) -> None:
    if not 1 <= epochs <= 500:
        raise ValueError("Depth Lab needs an epoch budget between 1 and 500.")


class DepthExperiment:
    """Matched comparison: same splits, shuffled batches, and update budget for every arm."""

    def __init__(self, seed: int = 7, epochs: int = DEFAULT_DEPTH_EPOCHS,
                 dataset: str = "spirals", comparison: str = "depth") -> None:
        check_epochs(epochs)
        if comparison not in STUDY_ARMS:
            raise ValueError(f"Unknown comparison: {comparison}")
        self.seed, self.epoch_limit, self.epoch = seed, epochs, 0
        self.dataset, self.comparison = dataset, comparison
        self.primary = STUDY_ARMS[comparison][0]
        self.data = ClassificationData.generate(seed, dataset)
        self.tracks: dict[str, DepthTrack] = {}
        for name in STUDY_ARMS[comparison]:
            shape, settings = MODEL_SPECS[name]
            self.tracks[name] = DepthTrack(DenseNetwork(shape, seed, settings), self.data.validation)
        self._shuffle = Random(f"spiral-batches:{seed}")
        self.test_scores: dict[str, Score] | None = None

    def step(self) -> None:
        if self.test_scores is not None:
            raise RuntimeError("The paired experiment has finished. Reset before training again.")
        order = list(self.data.train)
        self._shuffle.shuffle(order)
        for start in range(0, len(order), MINIBATCH):
            batch = order[start:start + MINIBATCH]
            for track in self.tracks.values():
                track.model.train_batch(batch)
        self.epoch += 1
        for track in self.tracks.values():
            track.validate(self.data.validation)
        if self.epoch == self.epoch_limit:
            self.test_scores = {name: track.finish(self.data.test) for name, track in self.tracks.items()}

    def embeddings(self) -> list[Embedding]:
        model = self.tracks[self.primary].model
        points: list[Embedding] = []
        for a, b, target in self.data.validation:
            states = model.activations(a, b)
            h1, h2, h3 = states[-2]
            points.append(Embedding((a, b), (h1, h2, h3), target, states[-1][0]))
        return points

    def report(self) -> dict[str, object]:
        return {
            "benchmark": ("spiral-depth-vs-width-v1" if (self.dataset, self.comparison) == ("spirals", "depth")
                          else "matched-classifiers-v1"), "seed": self.seed,
            "dataset": self.dataset, "comparison": self.comparison, "reference_model": self.primary,
            "epoch_limit": self.epoch_limit, "epochs_completed": self.epoch,
            "split_sizes": {"train": len(self.data.train), "validation": len(self.data.validation), "test": len(self.data.test)},
            **({"optimizer": self.tracks[self.primary].model.settings.optimizer_report()} if self.comparison == "depth" else {}),
            "models": {name: {**t.model.configuration(), "updates": t.model.updates, "best_epoch": t.best_epoch,
                              "validation_by_epoch": [asdict(score) for score in t.history]}
                       for name, t in self.tracks.items()},
            "test": None if self.test_scores is None else {k: asdict(v) for k, v in self.test_scores.items()},
        }


def paired_accuracy_intervals(rows: Sequence[dict[str, Score]]) -> dict[str, dict[str, float]]:
    """Bootstrap whole seed runs; never resample the arms or test examples independently."""
    n = len(rows)
    if n < 2:
        raise ValueError("Confidence intervals need at least two seed runs.")
    names = tuple(rows[0])
    if len(names) < 2 or any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("Each seed must supply scores for the same comparison arms.")
    columns = {name: [100 * row[name].accuracy for row in rows] for name in names}
    reference = names[0]
    for other in names[1:]:
        columns[f"{reference} - {other}"] = [a - b for a, b in zip(columns[reference], columns[other])]
    draws: dict[str, list[float]] = {name: [] for name in columns}
    rng = Random(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAP_DRAWS):
        indices = rng.choices(range(n), k=n)
        for name, scores in columns.items():
            draws[name].append(fmean(scores[i] for i in indices))

    def percentile(ordered: list[float], q: float) -> float:
        pos = (len(ordered) - 1) * q
        i = int(pos)
        return ordered[i] + (pos - i) * (ordered[i + 1] - ordered[i])

    result: dict[str, dict[str, float]] = {}
    for name, samples in draws.items():
        samples.sort()
        result[name] = {"mean": fmean(columns[name]), "low": percentile(samples, 0.025), "high": percentile(samples, 0.975)}
    return result


def check_seed_count(seeds: int) -> None:
    if not 2 <= seeds <= 100:
        raise ValueError("A study needs 2 to 100 distinct consecutive seeds.")


def depth_study(first_seed: int, seeds: int, epochs: int, datasets: Sequence[str], comparison: str) -> dict[str, object]:
    check_seed_count(seeds)
    if not datasets or len(set(datasets)) != len(datasets) or any(d not in DATASETS for d in datasets):
        raise ValueError("Specify one or more distinct supported datasets.")
    studies: dict[str, object] = {}
    configurations: dict[str, dict[str, object]] = {}
    for dataset in datasets:
        results: list[dict[str, Score]] = []
        by_seed: list[dict[str, object]] = []
        for seed in range(first_seed, first_seed + seeds):
            run = DepthExperiment(seed, epochs, dataset, comparison)
            while run.test_scores is None:
                run.step()
            if not configurations:
                configurations = {k: t.model.configuration() for k, t in run.tracks.items()}
            results.append(run.test_scores)
            by_seed.append({"seed": seed, "test": {k: asdict(s) for k, s in run.test_scores.items()},
                            "best_epochs": {k: t.best_epoch for k, t in run.tracks.items()},
                            "updates_per_model": run.tracks[run.primary].model.updates})
        studies[dataset] = {"accuracy_percent": paired_accuracy_intervals(results), "by_seed": by_seed}
    return {"study": "matched-seed-study-v1", "first_seed": first_seed, "seed_count": seeds, "epochs": epochs,
            "comparison": comparison, "models": configurations, "datasets": studies,
            "interval": {"method": "paired percentile bootstrap of seed means", "confidence": 0.95,
                         "resampling_unit": "seed", "resamples": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
                         "units": "accuracy percent; reference minus comparator in percentage points"}}


def decision_plane(output_row: Sequence[float]) -> list[Point3D]:
    """Intersect the output logit's zero plane with the [-1, 1]^3 tanh activation cube."""
    if len(output_row) != 4:
        raise ValueError("The readout needs three weights and a bias.")
    vertices: set[Point3D] = set()
    for i, weight in enumerate(output_row[:3]):
        if weight == 0:
            continue
        j, k = (i + 1) % 3, (i + 2) % 3
        for u in (-1.0, 1.0):
            for v in (-1.0, 1.0):
                t = -(output_row[-1] + u * output_row[j] + v * output_row[k]) / weight
                if -1 <= t <= 1:
                    p = [0.0, 0.0, 0.0]
                    p[i], p[j], p[k] = t, u, v
                    vertices.add((p[0], p[1], p[2]))
    if len(vertices) < 3:
        return []
    normal_axis = max(range(3), key=lambda i: abs(output_row[i]))
    j, k = (normal_axis + 1) % 3, (normal_axis + 2) % 3
    cj, ck = (sum(p[axis] for p in vertices) / len(vertices) for axis in (j, k))
    return sorted(vertices, key=lambda p: atan2(p[k] - ck, p[j] - cj))


class Visualizer:
    def __init__(self, root: tk.Tk, *, seed: int = 7, budget: int = DEFAULT_BUDGET,
                 depth_epochs: int = DEFAULT_DEPTH_EPOCHS, dataset: str = "spirals",
                 comparison: str = "depth", acquisition: str = "adaptive") -> None:
        self.root = root
        self.manual_network = XorNetwork()
        self.mission = ExperimentAgent(seed, budget, acquisition)
        self.depth = DepthExperiment(seed, depth_epochs, dataset, comparison)
        self.lab: Lab = "model"
        self._embeddings: list[Embedding] = []
        self._plane: list[Point3D] = []
        self._depth_probe: int | None = None
        self.manual_view = DEFAULT_VIEW
        self.timer: str | None = None
        self.anim_timer: str | None = None
        self.frame = 0
        self.view = DEFAULT_VIEW
        self.yaw, self.pitch, self.zoom = DEFAULT_CAMERA
        self._drag_last: tuple[int, int] | None = None
        self._scene: tuple[int, int, list[float], float] | None = None
        self._surface: list[list[float]] = []
        self._edges: list[tuple[int, float, float, float, float, float]] = []
        families = set(tkfont.families(root))
        self.family = next((name for name in FONT_CANDIDATES if name in families), "Helvetica")

        root.title("Neural Lab - XOR")
        root.configure(bg=BG)
        root.geometry("1120x720")
        root.minsize(1040, 660)
        self._style()
        self._build()
        self._sync_controls()
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<ButtonPress-1>", self._drag_start)
        self.canvas.bind("<B1-Motion>", self._drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._drag_end)
        self.canvas.bind("<Double-Button-1>", lambda _: self._reset_camera())
        self.canvas.bind("<MouseWheel>", lambda event: self._zoom_by(1.1 if event.delta > 0 else 1 / 1.1))
        self.canvas.bind("<Button-4>", lambda _: self._zoom_by(1.1))
        self.canvas.bind("<Button-5>", lambda _: self._zoom_by(1 / 1.1))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.set_view(DEFAULT_VIEW)
        self._animate()

    @property
    def agent_mode(self) -> bool:
        return self.lab == "agent"

    @property
    def network(self) -> XorNetwork:
        if self.lab == "depth":
            raise RuntimeError("Depth Lab has multiple models; use the experiment's tracks.")
        return self.mission.agent.model if self.agent_mode else self.manual_network

    def _font(self, size: int, weight: str = "normal") -> tuple[str, int, str]:
        return (self.family, size, weight)

    def _style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TButton", background=PANEL_HI, foreground=TEXT, focuscolor=PANEL_HI,
                        lightcolor=PANEL_HI, darkcolor=PANEL_HI, bordercolor=PANEL_HI, borderwidth=0,
                        focusthickness=0, relief="flat", padding=(18, 9), font=self._font(10, "bold"))
        style.map("TButton", background=[("disabled", PANEL), ("pressed", BORDER), ("active", BORDER)],
                  foreground=[("disabled", MUTED)])
        style.configure("Accent.TButton", background=CYAN, foreground=ON_ACCENT, focuscolor=CYAN,
                        lightcolor=CYAN, darkcolor=CYAN, bordercolor=CYAN)
        style.map("Accent.TButton", background=[("pressed", "#0ea5c6"), ("active", "#67e8f9")])
        style.configure("Seg.TButton", background=PANEL_HI, foreground=MUTED, focuscolor=PANEL_HI,
                        lightcolor=PANEL_HI, darkcolor=PANEL_HI, bordercolor=PANEL_HI,
                        padding=(12, 5), font=self._font(9, "bold"))
        style.map("Seg.TButton", background=[("active", BORDER)], foreground=[("active", TEXT)])
        style.configure("Active.Seg.TButton", background=CYAN, foreground=ON_ACCENT, focuscolor=CYAN,
                        lightcolor=CYAN, darkcolor=CYAN, bordercolor=CYAN)
        style.map("Active.Seg.TButton", background=[("active", "#67e8f9")], foreground=[("active", ON_ACCENT)])
        style.configure("TCombobox", fieldbackground=PANEL_HI, background=PANEL_HI, foreground=TEXT,
                        arrowcolor=CYAN, bordercolor=BORDER, lightcolor=PANEL_HI, darkcolor=PANEL_HI,
                        selectbackground=PANEL_HI, selectforeground=TEXT, padding=6)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL_HI)], foreground=[("readonly", TEXT)],
                  selectbackground=[("readonly", PANEL_HI)], selectforeground=[("readonly", TEXT)])
        style.configure("Horizontal.TScale", background=CYAN, troughcolor=PANEL_HI, bordercolor=PANEL,
                        lightcolor=CYAN, darkcolor=CYAN, borderwidth=0)
        style.configure("Lab.TNotebook", background=BG, borderwidth=0)
        style.configure("Lab.TNotebook.Tab", background=PANEL_HI, foreground=TEXT, padding=(12, 6))
        style.map("Lab.TNotebook.Tab", background=[("selected", CYAN)], foreground=[("selected", ON_ACCENT)])
        style.configure("Budget.Horizontal.TProgressbar", background=CYAN, troughcolor=BORDER, borderwidth=0)
        for option, value in (("background", PANEL_HI), ("foreground", TEXT), ("selectBackground", CYAN),
                              ("selectForeground", ON_ACCENT)):
            self.root.option_add(f"*TCombobox*Listbox.{option}", value)

    def _card(self, parent: tk.Misc, title: str) -> tk.Frame:
        frame = tk.Frame(parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        tk.Label(frame, text=title, bg=PANEL, fg=MUTED, font=self._font(8, "bold")).pack(anchor="w", padx=14, pady=(10, 4))
        return frame

    def _chip(self, parent: tk.Misc, caption: str) -> tk.Label:
        chip = tk.Frame(parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1, padx=16, pady=6)
        chip.pack(side="right", padx=(10, 0))
        tk.Label(chip, text=caption, bg=PANEL, fg=MUTED, font=self._font(8, "bold")).pack(anchor="w")
        value = tk.Label(chip, text="0", width=8, anchor="w", bg=PANEL, fg=TEXT, font=self._font(16, "bold"))
        value.pack(anchor="w")
        return value

    def _slider(self, parent: tk.Misc, caption: str, variable: tk.DoubleVar, low: float, high: float) -> tk.Label:
        tk.Label(parent, text=caption, bg=PANEL, fg=MUTED, font=self._font(9)).pack(side="left", padx=(8, 4))
        ttk.Scale(parent, from_=low, to=high, variable=variable, length=90,
                  command=lambda _: self._sync_controls()).pack(side="left")
        value = tk.Label(parent, anchor="w", bg=PANEL, fg=TEXT, font=self._font(9, "bold"))
        value.pack(side="left", padx=(4, 0))
        return value

    def _restart_choice(self, bar: tk.Frame, choices: dict[str, str], selected: str) -> ttk.Combobox:
        box = ttk.Combobox(bar, state="readonly", width=max(map(len, choices.values())) + 1,
                           values=tuple(choices.values()))
        box.current(tuple(choices).index(selected))
        box.pack(side="left", padx=(5, 0))
        box.bind("<<ComboboxSelected>>", lambda _: self.reset())
        return box

    def _build(self) -> None:
        outer = tk.Frame(self.root, bg=BG, padx=22, pady=18)
        outer.pack(fill="both", expand=True)

        header = tk.Frame(outer, bg=BG)
        header.pack(fill="x")
        title = tk.Frame(header, bg=BG)
        title.pack(side="left")
        row = tk.Frame(title, bg=BG)
        row.pack(anchor="w")
        tk.Label(row, text="NEURAL", bg=BG, fg=CYAN, font=self._font(24, "bold")).pack(side="left")
        tk.Label(row, text=" LAB", bg=BG, fg=TEXT, font=self._font(24, "bold")).pack(side="left")
        tk.Label(title, text="Explore active learning and deep representations in 3D.",
                 bg=BG, fg=MUTED, font=self._font(10)).pack(anchor="w")
        self.accuracy_value = self._chip(header, "ACCURACY")
        self.loss_value = self._chip(header, "LOSS")
        self.epoch_value = self._chip(header, "EPOCH")

        footer = tk.Frame(outer, bg=BG)
        footer.pack(side="bottom", fill="x", pady=(14, 0))
        self.result = tk.Label(footer, bg=BG, fg=TEXT, font=self._font(13, "bold"))
        self.result.pack(anchor="w")
        self.help_text = tk.Label(footer, bg=BG, fg=MUTED, font=self._font(9), text=MANUAL_HINT)
        self.help_text.pack(anchor="w", pady=(2, 0))

        controls = tk.Frame(outer, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        controls.pack(side="bottom", fill="x", pady=(14, 0))
        bar = tk.Frame(controls, bg=PANEL, padx=16, pady=12)
        bar.pack(fill="x")
        self.input_controls = tk.Frame(bar, bg=PANEL)
        self.input_controls.pack(side="left")
        tk.Label(self.input_controls, text="Input pair", bg=PANEL, fg=MUTED, font=self._font(9)).pack(side="left", padx=(0, 8))
        self.choice = ttk.Combobox(self.input_controls, width=6, state="readonly", values=[f"{a}, {b}" for a, b, _ in SAMPLES])
        self.choice.current(1)
        self.choice.pack(side="left", padx=(0, 18))
        self.choice.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        self.train_button = ttk.Button(bar, text="\u25b6  Train", style="Accent.TButton", command=self.toggle_training)
        self.step_button = ttk.Button(bar, text="Step", command=self._step)
        self.reset_button = ttk.Button(bar, text="Reset", command=self.reset)
        for button in (self.train_button, self.step_button, self.reset_button):
            button.pack(side="left", padx=(0, 8))
        self.speed = tk.DoubleVar(value=4)
        self.rate = tk.DoubleVar(value=LEARNING_RATE)
        self.sliders = tk.Frame(bar, bg=PANEL)
        self.sliders.pack(side="left")
        self.speed_label = self._slider(self.sliders, "Speed", self.speed, 1, 40)
        self.rate_label = self._slider(self.sliders, "Learning rate", self.rate, 0.02, 1.0)
        self.depth_options = tk.Frame(bar, bg=PANEL)
        self.agent_options = tk.Frame(bar, bg=PANEL)
        for options in (self.depth_options, self.agent_options):
            tk.Label(options, text="Restart with:", bg=PANEL, fg=MUTED, font=self._font(9)).pack(side="left")
        self.dataset_choice = self._restart_choice(self.depth_options, DATASETS, self.depth.dataset)
        self.comparison_choice = self._restart_choice(self.depth_options, COMPARISONS, self.depth.comparison)
        self.acquisition_choice = self._restart_choice(self.agent_options, ACQUISITIONS, self.mission.acquisition)

        body = tk.Frame(outer, bg=BG)
        body.pack(fill="both", expand=True, pady=(16, 0))
        self.tabs = ttk.Notebook(body, style="Lab.TNotebook")
        self.tabs.pack(side="right", fill="y", padx=(16, 0))
        self.model_panel = tk.Frame(self.tabs, bg=BG)
        self.model_panel.columnconfigure(0, weight=1)
        self.model_panel.rowconfigure(0, weight=2)
        self.model_panel.rowconfigure(1, weight=1)
        self.agent_panel = tk.Frame(self.tabs, bg=PANEL, padx=10, pady=8)
        self.depth_panel = tk.Frame(self.tabs, bg=PANEL, padx=10, pady=8)
        self.tabs.add(self.model_panel, text="Model")
        self.tabs.add(self.agent_panel, text="Experiment agent")
        self.tabs.add(self.depth_panel, text="Depth Lab")
        network_card = self._card(body, "NETWORK")
        network_card.pack(side="left", fill="both", expand=True)
        tools = tk.Frame(network_card, bg=PANEL)
        tools.pack(fill="x", padx=14, pady=(0, 8))
        self.xor_views = tk.Frame(tools, bg=PANEL)
        self.xor_views.pack(side="left")
        self.depth_title = tk.Label(tools, text="REPRESENTATION LEARNING", bg=PANEL, fg=CYAN, font=self._font(10, "bold"))
        self.view_buttons: dict[str, ttk.Button] = {}
        for key, name in VIEWS:
            button = ttk.Button(self.xor_views, text=name, style="Seg.TButton", command=lambda view=key: self.set_view(view))
            button.pack(side="left", padx=(0, 6))
            self.view_buttons[key] = button
        self.autorotate = tk.BooleanVar(value=True)
        tk.Checkbutton(tools, text="Auto-rotate", variable=self.autorotate, bg=PANEL, fg=TEXT, selectcolor=PANEL_HI,
                       activebackground=PANEL, activeforeground=TEXT, highlightthickness=0, bd=0,
                       font=self._font(9)).pack(side="right")
        self.hint = tk.Label(tools, bg=PANEL, fg=MUTED, font=self._font(8))
        self.hint.pack(side="right", padx=(0, 14))
        self.canvas = tk.Canvas(network_card, width=640, height=380, bg=PANEL, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        heat_card = self._card(self.model_panel, "DECISION MAP")
        heat_card.grid(row=0, column=0, sticky="nsew")
        tk.Label(heat_card, text="Cyan: predicts 1   Pink: predicts 0", bg=PANEL, fg=MUTED,
                 font=self._font(8)).pack(side="bottom", pady=(3, 5))
        self.heat = tk.Canvas(heat_card, width=HEAT_SIZE, height=HEAT_SIZE, bg=BG, highlightthickness=0)
        self.heat.pack(fill="both", expand=True, padx=14)
        self.heat_bounds: tuple[float, float, float] = (0, 0, HEAT_SIZE)
        cell = HEAT_SIZE // HEAT_CELLS
        self._cells = [
            [self.heat.create_rectangle(c * cell, r * cell, (c + 1) * cell, (r + 1) * cell, outline="", fill=NEUTRAL)
             for c in range(HEAT_CELLS)]
            for r in range(HEAT_CELLS)
        ]
        self.heat.bind("<Configure>", self._resize_heatmap)

        loss_card = self._card(self.model_panel, "LOSS OVER TIME")
        loss_card.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        self.loss_canvas = tk.Canvas(loss_card, width=LOSS_WIDTH, height=LOSS_HEIGHT, bg=PANEL, highlightthickness=0)
        self.loss_canvas.pack(fill="both", expand=True, padx=14, pady=(0, 5))
        self.loss_canvas.bind("<Configure>", lambda _: self._draw_loss())
        self._build_mission_panel()
        self._build_depth_panel()
        self.model_panel.bind("<Map>", lambda _: self._change_lab("model"))
        self.agent_panel.bind("<Map>", lambda _: self._change_lab("agent"))
        self.depth_panel.bind("<Map>", lambda _: self._change_lab("depth"))

    def _build_depth_panel(self) -> None:
        panel = self.depth_panel
        self.depth_heading = tk.Label(panel, fg=CYAN, bg=PANEL, font=self._font(10, "bold"))
        self.depth_heading.pack(anchor="w")
        self.depth_specs = tk.Label(panel, bg=PANEL, fg=TEXT, justify="left", font=self._font(9), wraplength=238)
        self.depth_specs.pack(anchor="w", pady=6)
        self.depth_progress = ttk.Progressbar(panel, maximum=self.depth.epoch_limit, style="Budget.Horizontal.TProgressbar")
        self.depth_progress.pack(fill="x")
        self.depth_status = tk.Label(panel, bg=PANEL, fg=TEXT, justify="left", anchor="w", wraplength=238)
        self.depth_status.pack(fill="x", pady=7)
        ttk.Button(panel, text="Save comparison (JSON)", command=self._save_report).pack(side="bottom", fill="x", pady=(6, 0))
        self.depth_legend = tk.Frame(panel, bg=PANEL)
        self.depth_legend.pack(side="bottom", anchor="w")
        tk.Label(panel, text="VALIDATION LOSS", bg=PANEL, fg=MUTED, font=self._font(8, "bold")).pack(anchor="w")
        self.depth_chart = tk.Canvas(panel, width=LOSS_WIDTH, height=LOSS_HEIGHT, bg=PANEL, highlightthickness=0)
        self.depth_chart.pack(fill="both", expand=True)
        self.depth_chart.bind("<Configure>", lambda _: self._draw_depth_loss())
        self._label_comparison()

    def _label_comparison(self) -> None:
        run = self.depth
        self.depth_heading.configure(text=COMPARISONS[run.comparison].upper())
        if run.comparison == "depth":
            details = "\n".join(f"{MODEL_NAMES[k]}: " + " \u2192 ".join(map(str, t.model.widths)) for k, t in run.tracks.items())
        elif run.comparison == "optimizer":
            details = f"Adam vs SGD, momentum {SGD_MOMENTUM:g}.\nIdentical initial weights; rate {MODEL_RATE:g}."
        else:
            config = run.tracks["both"].model.settings
            details = f"Dropout {config.dropout:.0%}; decay {config.weight_decay:g}.\nCompare neither, each, and both."
        self.depth_specs.configure(text=f"{details}\n{run.tracks[run.primary].model.parameter_count} parameters each. Same batches.")
        for widget in self.depth_legend.winfo_children():
            widget.destroy()
        for i, (name, color) in enumerate(zip(run.tracks, CURVE_COLORS)):
            tk.Label(self.depth_legend, text=MODEL_NAMES[name], fg=color, bg=PANEL,
                     font=self._font(8, "bold")).grid(row=i // 2, column=i % 2, sticky="w", padx=(0, 10))

    def _build_mission_panel(self) -> None:
        panel = self.agent_panel
        tk.Label(panel, text="LABEL-BUDGET MISSION", fg=CYAN, bg=PANEL, font=self._font(10, "bold")).pack(anchor="w")
        tk.Label(panel, text=f"Reach {VALIDATION_GOAL:.0%} validation accuracy before the labels run out.",
                 fg=TEXT, bg=PANEL, wraplength=228, justify="left").pack(anchor="w", pady=(2, 6))
        self.budget_bar = ttk.Progressbar(panel, maximum=self.mission.budget, style="Budget.Horizontal.TProgressbar")
        self.budget_bar.pack(fill="x")
        self.mission_status = tk.Label(panel, fg=TEXT, bg=PANEL, justify="left", anchor="w", wraplength=240)
        self.mission_status.pack(fill="x", pady=6)
        ttk.Button(panel, text="Save evidence (JSON)", command=self._save_report).pack(side="bottom", fill="x", pady=(6, 0))
        tk.Label(panel, text="DECISIONS  /  NEWEST FIRST", fg=MUTED, bg=PANEL,
                 font=self._font(8, "bold")).pack(anchor="w")
        self.journal = ScrolledText(panel, width=28, height=8, wrap="word", padx=8, pady=6, bg=BG, fg=TEXT,
                                    relief="flat", font=self._font(9))
        self.journal.pack(fill="both", expand=True)
        self.journal.tag_configure("kept", foreground=GREEN)
        self.journal.tag_configure("rejected", foreground=AMBER)
        self._update_journal()

    def _update_journal(self) -> None:
        m = self.mission
        used = len(m.agent.labels)
        self.budget_bar.configure(value=used)
        status = (f"{used}/{m.budget} labels per policy  |  seed {m.seed}\n"
                  f"Validation: agent {m.agent.score.accuracy:.0%} / random {m.baseline.score.accuracy:.0%}")
        if m.test_scores is None:
            status += "\nTest set sealed until the mission stops."
        else:
            status += (f"\n{m.stop_reason}\nTest: agent {m.test_scores['agent'].accuracy:.1%}"
                       f" / random {m.test_scores['random'].accuracy:.1%}")
        self.mission_status.configure(text=status)
        self.journal.configure(state="normal")
        self.journal.delete("1.0", "end")
        for d in reversed(m.decisions):
            trial = d.agent
            tag = "kept" if trial.accepted else "rejected"
            self.journal.insert("end", f"{d.number:02d} / {d.policy.upper()} / {tag.upper()}\n", tag)
            self.journal.insert("end", f"{d.reason}\n+{len(trial.queries)} labels. Validation loss: "
                                f"{trial.before.loss:.3f} -> {trial.candidate.loss:.3f}.\n")
            if d.feedback:
                predicted = sum(item.predicted_error for item in d.feedback)
                actual = sum(item.mistake for item in d.feedback)
                self.journal.insert("end", f"Pre-query mistakes: expected {predicted:.1f}, observed {actual}.\n")
            self.journal.insert("end", "\n")
        self.journal.insert("end", "Start: both policies share the same four corner labels and initial weights.")
        self.journal.configure(state="disabled")
        self.journal.yview_moveto(0)

    def _save_report(self) -> None:
        experiment = self.depth if self.lab == "depth" else self.mission
        prefix = "neural-depth" if self.lab == "depth" else "neural-lab"
        name = filedialog.asksaveasfilename(parent=self.root, title="Save experiment evidence",
                                            defaultextension=".json", filetypes=[("JSON report", "*.json")],
                                            initialfile=f"{prefix}-seed-{experiment.seed}.json")
        if name:
            try:
                Path(name).write_text(encode_report(experiment.report()) + "\n", encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("Could not save report", str(exc), parent=self.root)

    def _change_lab(self, lab: Lab) -> None:
        if lab == self.lab:
            return
        if self.lab == "model":
            self.manual_view = self.view
        self.lab = lab
        self.pause()
        if lab == "depth":
            self.input_controls.pack_forget()
            self.xor_views.pack_forget()
            self.depth_title.pack(side="left")
        else:
            self.depth_title.pack_forget()
            self.xor_views.pack(side="left")
            self.input_controls.pack(side="left", before=self.train_button)
        for controls in (self.sliders, self.agent_options, self.depth_options):
            controls.pack_forget()
        {"model": self.sliders, "agent": self.agent_options, "depth": self.depth_options}[lab].pack(side="left")
        self.root.title("Neural Lab - Matched experiments" if lab == "depth" else "Neural Lab - XOR")
        self.help_text.configure(text={
            "model": MANUAL_HINT,
            "agent": "Showing the retained model. Surface dots are acquired labels; gold rings mark the latest batch.",
            "depth": DEPTH_HINT,
        }[lab])
        self.set_view({"model": self.manual_view, "agent": "surface", "depth": "embedding"}[lab])

    def _epochs_per_frame(self) -> int:
        return max(1, round(self.speed.get()))

    def _sync_controls(self) -> None:
        self.manual_network.learning_rate = self.rate.get()
        self.speed_label.configure(text=f"{self._epochs_per_frame()} epochs/tick")
        self.rate_label.configure(text=f"{self.rate.get():.2f}")

    def advance(self, epochs: int = 1) -> None:
        if self.lab != "model":
            raise RuntimeError("Manual training is only available in the Model tab.")
        for _ in range(epochs):
            self.manual_network.train_epoch()
        self.refresh()

    def _step(self) -> None:
        if self.lab == "model":
            self.advance()
            return
        if self.lab == "agent":
            self.mission.step()
            self._update_journal()
        else:
            self.depth.step()
        self.refresh()
        if self._finished():
            self.pause()

    def _finished(self) -> bool:
        return ((self.lab == "agent" and self.mission.stop_reason is not None)
                or (self.lab == "depth" and self.depth.test_scores is not None))

    def _set_run_controls(self, running: bool) -> None:
        done = self._finished()
        depth_start = "Train both" if len(self.depth.tracks) == 2 else "Train all"
        start, step, reset = {"model": ("\u25b6  Train", "Step", "Reset"), "agent": ("Run agent", "Next decision", "New mission"),
                              "depth": (depth_start, "Step epoch", "Restart")}[self.lab]
        self.train_button.configure(text="\u275a\u275a  Pause" if running else start, state="disabled" if done else "normal")
        self.step_button.configure(text=step, state="disabled" if running or done else "normal")
        self.reset_button.configure(text=reset)

    def toggle_training(self) -> None:
        if self.timer is not None:
            self.pause()
        else:
            self._set_run_controls(True)
            self._tick()

    def _tick(self) -> None:
        self.timer = None
        if self.lab == "model":
            self.advance(self._epochs_per_frame())
        else:
            self._step()
            if self._finished():
                return
        self.timer = self.root.after({"model": 60, "agent": 750, "depth": 25}[self.lab], self._tick)

    def pause(self) -> None:
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self._set_run_controls(False)

    def reset(self) -> None:
        if self.lab == "agent":
            acquisition = tuple(ACQUISITIONS)[self.acquisition_choice.current()]
            self.mission = ExperimentAgent(self.mission.seed, self.mission.budget, acquisition)
            self._update_journal()
        elif self.lab == "depth":
            dataset = tuple(DATASETS)[self.dataset_choice.current()]
            comparison = tuple(COMPARISONS)[self.comparison_choice.current()]
            self.depth = DepthExperiment(self.depth.seed, self.depth.epoch_limit, dataset, comparison)
            self._depth_probe = None
            self._label_comparison()
        else:
            self.manual_network = XorNetwork()
            self._sync_controls()
        self.pause()
        self.refresh()

    def close(self) -> None:
        self.pause()
        if self.anim_timer is not None:
            self.root.after_cancel(self.anim_timer)
            self.anim_timer = None
        self.root.destroy()

    def _canvas_size(self) -> tuple[int, int]:
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width <= 1 or height <= 1:
            return int(self.canvas["width"]), int(self.canvas["height"])
        return width, height

    def _on_resize(self, _event: tk.Event) -> None:
        if self.view == "network2d":
            self._draw_grid()
        self.refresh()

    def set_view(self, view: str) -> None:
        if (self.lab == "depth" and view != "embedding") or (self.lab != "depth" and view not in self.view_buttons):
            raise ValueError(f"View {view!r} is not available in the {self.lab} lab.")
        self.view = view
        for key, button in self.view_buttons.items():
            button.configure(style="Active.Seg.TButton" if key == view else "Seg.TButton")
        self.hint.configure(text="" if view == "network2d" else "Drag to rotate, scroll to zoom")
        self.canvas.delete("all")
        if view == "network2d":
            self._draw_grid()
        self.refresh()

    def _drag_start(self, event: tk.Event) -> None:
        if self.lab == "depth" and event.x < self._canvas_size()[0] * RAW_PANEL_FRACTION:
            hits = set(self.canvas.find_overlapping(event.x - 2, event.y - 2, event.x + 2, event.y + 2))
            inputs = self.canvas.find_withtag("raw-input")
            self._depth_probe = next((i for i in reversed(range(len(inputs))) if inputs[i] in hits), None)
            self._drag_last = None
            self._show_probe()
            self._render_3d()
            return
        self._drag_last = (event.x, event.y)

    def _drag_move(self, event: tk.Event) -> None:
        if self._drag_last is None or self.view == "network2d":
            return
        last_x, last_y = self._drag_last
        self.yaw += (event.x - last_x) * 0.01
        self.pitch = max(-1.3, min(1.3, self.pitch + (event.y - last_y) * 0.01))
        self._drag_last = (event.x, event.y)
        self._render_3d()

    def _drag_end(self, _event: tk.Event) -> None:
        self._drag_last = None

    def _zoom_by(self, factor: float) -> None:
        self.zoom = max(0.5, min(2.5, self.zoom * factor))
        if self.view != "network2d":
            self._render_3d()

    def _reset_camera(self) -> None:
        self.yaw, self.pitch, self.zoom = DEFAULT_CAMERA
        if self.view != "network2d":
            self._render_3d()

    def _draw_grid(self) -> None:
        self.canvas.delete("grid")
        width, height = self._canvas_size()
        dot = mix(PANEL, BORDER, 0.7)
        for x in range(14, width, 26):
            for y in range(14, height, 26):
                self.canvas.create_rectangle(x, y, x + 1, y + 1, fill=dot, outline="", tags="grid")
        self.canvas.tag_lower("grid")

    def refresh(self) -> None:
        if self.lab == "depth":
            self._refresh_depth()
            return
        a, b, target = SAMPLES[self.choice.current()]
        hidden, probability = self.network.forward(a, b)
        self._scene = (a, b, hidden, probability)
        if self.view == "surface":
            self._surface = self._sample_surface()
        self._draw_scene()
        if self.lab == "agent":
            score = self.mission.agent.score
        else:
            self._update_heatmap(a, b)
            self._draw_loss()
            score = Score.measure(self.network, SAMPLES)
        self._show_score(self.network.epoch, score)
        prediction = int(probability >= 0.5)
        self.result.configure(
            text=f"{a} XOR {b}     Target: {target}     Prediction: {prediction}     P(1): {probability:.1%}",
            fg=GREEN if prediction == target else AMBER,
        )

    def _show_score(self, epoch: int, score: Score) -> None:
        self.epoch_value.configure(text=f"{epoch:,}")
        self.loss_value.configure(text=f"{score.loss:.4f}")
        self.accuracy_value.configure(text=f"{score.correct}/{score.total}", fg=GREEN if score.correct == score.total else TEXT)

    def _refresh_depth(self) -> None:
        run = self.depth
        primary = run.tracks[run.primary]
        self._embeddings = run.embeddings()
        self._plane = decision_plane(primary.model.weights[-1][0])
        self._show_probe()
        self._render_3d()
        self._draw_depth_loss()
        self.depth_progress.configure(value=run.epoch)
        status = (f"Epoch {run.epoch}/{run.epoch_limit}   |   Seed {run.seed}\n"
                  f"Updates per model: {primary.model.updates}\n")
        if run.test_scores is None:
            split = "Validation"
            scores = {name: track.history[-1] for name, track in run.tracks.items()}
            status += "Test set sealed until training ends."
        else:
            split, scores = "Test", run.test_scores
            checkpoints = ", ".join(f"{MODEL_NAMES[n]} {t.best_epoch}" for n, t in run.tracks.items())
            status += f"Best validation epochs: {checkpoints}."
        self.depth_status.configure(text=status)
        self._show_score(run.epoch, scores[run.primary])
        values = "    ".join(f"{MODEL_NAMES[n]}: {s.correct}/{s.total}" for n, s in scores.items())
        self.result.configure(text=f"{split} accuracy    {values}", fg=TEXT)

    def _show_probe(self) -> None:
        if self._depth_probe is None:
            self.help_text.configure(text=DEPTH_HINT)
            return
        point = self._embeddings[self._depth_probe]
        vector = ", ".join(f"{h:+.3f}" for h in point.hidden)
        self.help_text.configure(text=f"Point {self._depth_probe + 1}  |  class {point.target}  |  hidden = ({vector})"
                                 f"  |  P(class 1) = {sigmoid(point.logit):.2%}")

    def _draw_scene(self) -> None:
        if self.view == "network2d" and self._scene is not None:
            self._draw_network(*self._scene)
        else:
            self._render_3d()

    def _draw_network(self, a: int, b: int, hidden: list[float], probability: float) -> None:
        canvas = self.canvas
        canvas.delete("scene", "pulse")
        width, height = self._canvas_size()
        left, middle, right = 0.13 * width, 0.5 * width, 0.87 * width
        top, bottom = 56, 28

        def centers(count: int) -> list[float]:
            return [top + (height - top - bottom) * (i + 0.5) / count for i in range(count)]

        inputs_y, hidden_y, output_y = centers(2), centers(len(hidden)), centers(1)[0]
        radius = max(16, min(30, (height - top - bottom) / len(hidden) * 0.36))
        self._edges = []
        for j, y in enumerate(hidden_y):
            for iy, value, weight in zip(inputs_y, (a, b), self.network.hidden_weights[j]):
                self._edge(0, left, iy, middle, y, weight, weight * value)
            weight = self.network.output_weights[j]
            self._edge(1, middle, y, right, output_y, weight, weight * hidden[j])

        for x, heading in ((left, "INPUT"), (middle, "HIDDEN LAYER"), (right, "OUTPUT")):
            canvas.create_text(x, 26, text=heading, fill=MUTED, font=self._font(8, "bold"), tags="scene")
        for y, name, value in zip(inputs_y, "AB", (a, b)):
            self._node(left, y, f"{name}\n{value}", mix(BORDER, AMBER, value), value, radius)
        for j, (y, activation) in enumerate(zip(hidden_y, hidden), start=1):
            self._node(middle, y, f"H{j}\n{activation:+.2f}", signed_color(activation), abs(activation), radius)
        evidence = 2 * probability - 1
        self._node(right, output_y, f"P(1)\n{probability:.1%}", signed_color(evidence), abs(evidence), radius + 8)

    def _edge(self, layer: int, x1: float, y1: float, x2: float, y2: float, weight: float, signal: float) -> None:
        strength = min(abs(weight) / 2.5, 1.0)
        active = min(abs(signal), 1.0)
        color = mix(PANEL, PINK if weight < 0 else CYAN, 0.10 + 0.60 * strength * (0.35 + 0.65 * active))
        self.canvas.create_line(x1, y1, x2, y2, fill=color, width=1 + 3.5 * strength, capstyle="round", tags="scene")
        self._edges.append((layer, x1, y1, x2, y2, signal))

    def _node(self, x: float, y: float, label: str, color: str, glow: float, radius: float) -> None:
        for extra, strength in ((14, 0.07), (9, 0.13), (4, 0.24)):
            r = radius + extra
            self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=mix(PANEL, color, strength * min(glow, 1) * 2.5),
                                    outline="", tags=("scene", "node"))
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=mix(PANEL, color, 0.16),
                                outline=color, width=2, tags=("scene", "node"))
        self.canvas.create_text(x, y, text=label, fill=TEXT, justify="center", font=self._font(9, "bold"),
                                tags=("scene", "node"))

    def _animate(self) -> None:
        self.frame += 1
        if self.view == "network2d":
            self._draw_pulses()
        else:
            rotating = self.autorotate.get() and self._drag_last is None
            if rotating:
                # Integrates to a gentle left-right sway so the layers keep reading left to right.
                self.yaw += SWAY_SPEED * cos(self.frame * 0.015)
            if rotating or self.lab != "depth":
                self._render_3d()
        self.anim_timer = self.root.after(FRAME_MS, self._animate)

    def _draw_pulses(self) -> None:
        """Send signals through layer one, then layer two, so the forward pass reads left to right."""
        self.canvas.delete("pulse")
        cycle = (self.frame * 0.018) % 2.2
        for layer, x1, y1, x2, y2, signal in self._edges:
            progress = cycle - layer * 1.1
            if not 0 <= progress <= 1 or abs(signal) < 0.05:
                continue
            color = PINK if signal < 0 else CYAN
            size = 2.5 + min(abs(signal), 1.5) * 2
            for lag, fade in ((0.0, 1.0), (0.05, 0.5), (0.1, 0.25)):
                p = progress - lag
                if p < 0:
                    continue
                x, y = x1 + (x2 - x1) * p, y1 + (y2 - y1) * p
                self.canvas.create_oval(x - size, y - size, x + size, y + size, fill=mix(PANEL, color, fade),
                                        outline="", tags="pulse")
        if self._edges:
            self.canvas.tag_lower("pulse", "node")

    def _projector(self, width: float, height: float, span_x: float, span_y: float,
                   offset_x: float = 0.0) -> tuple[Callable[..., Projected], float]:
        unit = min(width / span_x, height / span_y) * self.zoom
        cos_y, sin_y = cos(self.yaw), sin(self.yaw)
        cos_p, sin_p = cos(self.pitch), sin(self.pitch)

        def project(x: float, y: float, z: float) -> Projected:
            turned_x = x * cos_y + z * sin_y
            turned_z = -x * sin_y + z * cos_y
            screen_up = y * cos_p + turned_z * sin_p
            depth = turned_z * cos_p - y * sin_p
            perspective = CAMERA_DISTANCE / (CAMERA_DISTANCE + depth)
            return Projected(offset_x + width / 2 + turned_x * unit * perspective, height / 2 - screen_up * unit * perspective,
                             perspective * unit, depth)

        return project, unit

    def _render_3d(self) -> None:
        """Redraw the whole 3D scene back to front, because the camera moves every frame."""
        self.canvas.delete("scene", "pulse")
        if self.lab == "depth":
            self._render_embeddings()
            return
        if self._scene is None:
            return
        width, height = self._canvas_size()
        if self.view == "surface":
            project, unit = self._projector(width, height, 3.8, 3.4)
            self._render_surface(project)
        else:
            project, unit = self._projector(width, height, 5.4, 3.4)
            self._render_network_3d(project, unit)

    def _render_embeddings(self) -> None:
        canvas = self.canvas
        width, height = self._canvas_size()
        split = width * RAW_PANEL_FRACTION
        ox, oy = split / 2, height / 2
        radius = min(split * 0.41, height * 0.37)
        project, unit = self._projector(width - split, height, 3.8, 3.6, offset_x=split)
        origin = project(0, 0, 0)
        for axis, tip in zip(("h1", "h2", "h3"), ((1.2, 0, 0), (0, 1.2, 0), (0, 0, 1.2))):
            end = project(*tip)
            canvas.create_line(origin.x, origin.y, end.x, end.y, fill=MUTED, tags="scene")
            canvas.create_text(end.x, end.y, text=axis, fill=TEXT, font=self._font(8), tags="scene")
        if self._plane:
            vertices = [project(*p) for p in self._plane]
            canvas.create_polygon(*[v for p in vertices for v in (p.x, p.y)], fill="", outline=GREEN,
                                  width=2, dash=(5, 3), tags=("scene", "readout-plane"))

        def dot(x: float, y: float, r: float, point: Embedding, tag: str) -> None:
            wrong = point.target != point.prediction
            canvas.create_oval(x - r, y - r, x + r, y + r, fill=CYAN if point.target else PINK,
                               outline=AMBER if wrong else BG, width=2 if wrong else 1, tags=("scene", tag))

        def highlight(x: float, y: float, r: float) -> None:
            canvas.create_oval(x - r, y - r, x + r, y + r, outline=TEXT, width=2, tags=("scene", "probe-ring"))

        def raw_xy(p: Embedding) -> Point:
            return ox + p.raw[0] * radius / 1.1, oy - p.raw[1] * radius / 1.1

        selected = self._embeddings[self._depth_probe] if self._depth_probe is not None else None
        cloud = [(project(*p.hidden), p) for p in self._embeddings]
        for projected, p in sorted(cloud, key=lambda pair: pair[0].depth, reverse=True):
            dot(projected.x, projected.y, 4.5 * projected.px / unit, p, "embedding")
        if selected is not None:
            pos = project(*selected.hidden)
            highlight(pos.x, pos.y, 4.5 * pos.px / unit + 4)
        # The fixed input inset stays readable even when the 3D view is zoomed in.
        canvas.create_rectangle(0, 0, split, height, fill=PANEL, outline="", tags="scene")
        canvas.create_rectangle(ox - radius, oy - radius, ox + radius, oy + radius, outline=BORDER, tags="scene")
        canvas.create_line(ox - radius, oy, ox + radius, oy, fill=BORDER, tags="scene")
        canvas.create_line(ox, oy - radius, ox, oy + radius, fill=BORDER, tags="scene")
        canvas.create_line(split, 32, split, height - 22, fill=BORDER, tags="scene")
        for p in self._embeddings:
            dot(*raw_xy(p), 3.5, p, "raw-input")
        if selected is not None:
            highlight(*raw_xy(selected), 7.5)
        for x, title in ((ox, DATASETS[self.depth.dataset]), ((split + width) / 2, f"{MODEL_NAMES[self.depth.primary]}: learned 3D representation")):
            canvas.create_text(x, 15, text=title, fill=TEXT, font=self._font(10, "bold"), tags="scene")
        legend = "Green outline: output probability = 50%" if self._plane else "No 50% boundary inside the activation cube"
        canvas.create_text((split + width) / 2, height - 12, text=legend,
                           fill=GREEN, font=self._font(8), tags="scene")

    def _paint_back_to_front(self, parts: list[DrawPart]) -> None:
        for _, draw, args in sorted(parts, key=lambda part: part[0], reverse=True):
            draw(*args)

    def _render_network_3d(self, project: Callable[..., Projected], unit: float) -> None:
        assert self._scene is not None
        canvas = self.canvas
        a, b, hidden, probability = self._scene
        count = len(hidden)
        input_points = [project(*position) for position in INPUT_POSITIONS]
        angles = [2 * pi * k / count + pi / 4 for k in range(count)]
        hidden_points = [project(0.0, HIDDEN_RING * sin(t), HIDDEN_RING * cos(t)) for t in angles]
        output_point = project(*OUTPUT_POSITION)

        for x, heading in zip(LAYER_X, ("INPUT", "HIDDEN LAYER", "OUTPUT")):
            corners = [project(x, y, z) for y, z in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
            canvas.create_polygon(*[v for c in corners for v in (c.x, c.y)], fill="", outline=mix(PANEL, BORDER, 0.9),
                                  tags="scene")
            label = project(x, 1.3, 0)
            canvas.create_text(label.x, label.y, text=heading, fill=MUTED, font=self._font(8, "bold"), tags="scene")

        parts: list[DrawPart] = []
        cycle = (self.frame * 0.018) % 2.2
        node_radius, output_radius = 0.24, 0.32

        def add_edge(layer: int, start: Projected, end: Projected, start_r: float, end_r: float,
                     weight: float, signal: float) -> None:
            dx, dy = end.x - start.x, end.y - start.y
            length = hypot(dx, dy)
            if length <= start_r + end_r + 4:
                return
            ux, uy = dx / length, dy / length
            line = (start.x + ux * start_r, start.y + uy * start_r, end.x - ux * end_r, end.y - uy * end_r)
            depth = (start.depth + end.depth) / 2
            scale = (start.px + end.px) / 2 / unit
            strength, active = min(abs(weight) / 2.5, 1.0), min(abs(signal), 1.0)
            tint = mix(PANEL, PINK if weight < 0 else CYAN,
                       (0.10 + 0.60 * strength * (0.35 + 0.65 * active)) * max(0.35, 1.0 - 0.14 * depth))
            parts.append((depth, self._line3d, (*line, tint, (1 + 3.2 * strength) * scale)))
            progress = cycle - layer * 1.1
            if 0 <= progress <= 1 and abs(signal) >= 0.05:
                parts.append((depth - 0.05, self._pulse3d, (*line, progress, signal, scale)))

        for j, point in enumerate(hidden_points):
            for source, value, weight in zip(input_points, (a, b), self.network.hidden_weights[j]):
                add_edge(0, source, point, node_radius * source.px, node_radius * point.px, weight, weight * value)
            weight = self.network.output_weights[j]
            add_edge(1, point, output_point, node_radius * point.px, output_radius * output_point.px,
                     weight, weight * hidden[j])

        for point, name, value in zip(input_points, "AB", (a, b)):
            parts.append((point.depth, self._sphere,
                          (point, f"{name}\n{value}", mix(BORDER, AMBER, value), value, node_radius, unit)))
        for j, (point, activation) in enumerate(zip(hidden_points, hidden), start=1):
            parts.append((point.depth, self._sphere,
                          (point, f"H{j}\n{activation:+.2f}", signed_color(activation), abs(activation),
                           node_radius, unit)))
        evidence = 2 * probability - 1
        parts.append((output_point.depth, self._sphere,
                      (output_point, f"P(1)\n{probability:.1%}", signed_color(evidence), abs(evidence),
                       output_radius, unit)))
        self._paint_back_to_front(parts)

    def _line3d(self, x1: float, y1: float, x2: float, y2: float, color: str, width: float) -> None:
        self.canvas.create_line(x1, y1, x2, y2, fill=color, width=width, capstyle="round", tags="scene")

    def _pulse3d(self, x1: float, y1: float, x2: float, y2: float, progress: float, signal: float,
                 scale: float) -> None:
        color = PINK if signal < 0 else CYAN
        size = (2.5 + min(abs(signal), 1.5) * 2) * scale
        for lag, fade in ((0.0, 1.0), (0.05, 0.5), (0.1, 0.25)):
            p = progress - lag
            if p >= 0:
                x, y = x1 + (x2 - x1) * p, y1 + (y2 - y1) * p
                self.canvas.create_oval(x - size, y - size, x + size, y + size, fill=mix(PANEL, color, fade),
                                        outline="", tags="scene")

    def _sphere(self, point: Projected, label: str, color: str, glow: float, radius: float, unit: float) -> None:
        canvas = self.canvas
        scale = point.px / unit
        shade = max(0.35, min(1.0, 1.0 - 0.14 * point.depth))
        color = mix(PANEL, color, shade)
        r = radius * point.px
        for extra, strength in ((14, 0.07), (9, 0.13), (4, 0.24)):
            g = r + extra * scale
            canvas.create_oval(point.x - g, point.y - g, point.x + g, point.y + g,
                               fill=mix(PANEL, color, strength * min(glow, 1) * 2.5), outline="", tags="scene")
        body = mix(PANEL, color, 0.2)
        canvas.create_oval(point.x - r, point.y - r, point.x + r, point.y + r, fill=body, outline=color,
                           width=max(1.0, 2 * scale), tags="scene")
        hx, hy, hr = point.x - 0.38 * r, point.y - 0.42 * r, 0.28 * r
        canvas.create_oval(hx - hr, hy - hr, hx + hr, hy + hr, fill=mix(body, TEXT, 0.16), outline="", tags="scene")
        canvas.create_text(point.x, point.y, text=label, fill=mix(PANEL, TEXT, 0.4 + 0.6 * shade), justify="center",
                           font=self._font(max(7, round(9 * scale)), "bold"), tags="scene")

    def _sample_surface(self) -> list[list[float]]:
        last = SURFACE_POINTS - 1
        return [[self.network.forward(j / last, i / last)[1] for j in range(SURFACE_POINTS)]
                for i in range(SURFACE_POINTS)]

    def _render_surface(self, project: Callable[..., Projected]) -> None:
        """Draw the output probability as a mesh over every (A, B) input; markers show each target."""
        assert self._scene is not None
        canvas = self.canvas
        selected = self._scene[:2]
        grid, size = self._surface, len(self._surface)
        step, origin = SURFACE_SPAN / (size - 1), -SURFACE_SPAN / 2
        points = [[project(origin + j * step, (grid[i][j] - 0.5) * SURFACE_RELIEF, origin + i * step)
                   for j in range(size)] for i in range(size)]

        floor = [project(x, -1.0, z) for x, z in ((-1.3, -1.3), (1.3, -1.3), (1.3, 1.3), (-1.3, 1.3))]
        canvas.create_polygon(*[v for c in floor for v in (c.x, c.y)], fill=mix(PANEL, BORDER, 0.3), outline=BORDER,
                              tags="scene")
        for text, position in (("A \u2192", (1.6, -1.0, -1.3)), ("B \u2192", (-1.3, -1.0, 1.6))):
            label = project(*position)
            canvas.create_text(label.x, label.y, text=text, fill=MUTED, font=self._font(9, "bold"), tags="scene")

        parts: list[DrawPart] = []
        for i in range(size - 1):
            for j in range(size - 1):
                corners = (points[i][j], points[i][j + 1], points[i + 1][j + 1], points[i + 1][j])
                height = (grid[i][j] + grid[i][j + 1] + grid[i + 1][j + 1] + grid[i + 1][j]) / 4
                parts.append((sum(c.depth for c in corners) / 4, self._quad,
                              (corners, signed_color(2 * height - 1, BORDER))))
        for sa, sb, target in SAMPLES:
            x, z = origin + sa * SURFACE_SPAN, origin + sb * SURFACE_SPAN
            prediction = self.network.forward(sa, sb)[1]
            on_surface = project(x, (prediction - 0.5) * SURFACE_RELIEF, z)
            marker = project(x, (target - 0.5) * MARKER_RELIEF, z)
            parts.append((min(on_surface.depth, marker.depth) - 0.25, self._marker,
                          (on_surface, marker, target, (sa, sb) == selected, abs(target - prediction) < 0.5)))
        if self.lab == "agent" and self.mission.decisions:
            recent = set(self.mission.decisions[-1].agent.queries)
            for sample in self.mission.agent.labels[len(SAMPLES):]:
                a, b, target = sample
                height = (self.network.forward(a, b)[1] - 0.5) * SURFACE_RELIEF
                point = project(origin + a * SURFACE_SPAN, height, origin + b * SURFACE_SPAN)
                parts.append((point.depth - 0.10, self._query_marker, (point, target, sample in recent)))
        self._paint_back_to_front(parts)

    def _query_marker(self, p: Projected, target: int, recent: bool) -> None:
        r = 5 if recent else 3
        self.canvas.create_oval(p.x - r, p.y - r, p.x + r, p.y + r, fill=CYAN if target else PINK,
                                outline=AMBER if recent else TEXT, width=2 if recent else 1, tags=("scene", "query"))

    def _quad(self, corners: tuple[Projected, ...], color: str) -> None:
        self.canvas.create_polygon(*[v for c in corners for v in (c.x, c.y)], fill=color,
                                   outline=mix(color, BG, 0.55), tags="scene")

    def _marker(self, on_surface: Projected, marker: Projected, target: int, selected: bool, close: bool) -> None:
        canvas = self.canvas
        canvas.create_line(on_surface.x, on_surface.y, marker.x, marker.y, fill=GREEN if close else AMBER, width=2,
                           dash=(3, 3), tags="scene")
        canvas.create_oval(on_surface.x - 3, on_surface.y - 3, on_surface.x + 3, on_surface.y + 3, fill=TEXT,
                           outline="", tags="scene")
        r = 0.13 * marker.px
        if selected:
            canvas.create_oval(marker.x - r - 5, marker.y - r - 5, marker.x + r + 5, marker.y + r + 5, outline=AMBER,
                               width=2, tags="scene")
        canvas.create_oval(marker.x - r, marker.y - r, marker.x + r, marker.y + r, fill=BG, outline=TEXT, width=2,
                           tags="scene")
        canvas.create_text(marker.x, marker.y, text=str(target), fill=TEXT, font=self._font(10, "bold"),
                           tags="scene")

    def _resize_heatmap(self, event: tk.Event) -> None:
        size = min(event.width, event.height)
        left, top = (event.width - size) / 2, (event.height - size) / 2
        self.heat_bounds = left, top, size
        cell = size / HEAT_CELLS
        for r, row in enumerate(self._cells):
            for c, item in enumerate(row):
                x, y = left + c * cell, top + r * cell
                self.heat.coords(item, x, y, x + cell, y + cell)
        if self.lab == "model":
            a, b, _ = SAMPLES[self.choice.current()]
            self._update_heatmap(a, b)

    def _update_heatmap(self, a: int, b: int) -> None:
        span = HEAT_HIGH - HEAT_LOW
        left, top, size = self.heat_bounds
        for r, row in enumerate(self._cells):
            input_b = HEAT_HIGH - span * (r + 0.5) / HEAT_CELLS
            for c, item in enumerate(row):
                _, probability = self.network.forward(HEAT_LOW + span * (c + 0.5) / HEAT_CELLS, input_b)
                self.heat.itemconfigure(item, fill=signed_color(2 * probability - 1, NEUTRAL))
        self.heat.delete("pt")
        self.heat.create_text(left + size - 6, top + size - 6, text="A \u2192", anchor="se", fill=TEXT,
                              font=self._font(8, "bold"), tags="pt")
        self.heat.create_text(left + 6, top + 6, text="B \u2191", anchor="nw", fill=TEXT, font=self._font(8, "bold"), tags="pt")
        for sa, sb, target in SAMPLES:
            x, y = left + (sa - HEAT_LOW) / span * size, top + (HEAT_HIGH - sb) / span * size
            if (sa, sb) == (a, b):
                self.heat.create_oval(x - 17, y - 17, x + 17, y + 17, outline=AMBER, width=2, tags="pt")
            self.heat.create_oval(x - 11, y - 11, x + 11, y + 11, fill=BG, outline=TEXT, width=2, tags="pt")
            self.heat.create_text(x, y, text=str(target), fill=TEXT, font=self._font(10, "bold"), tags="pt")

    def _draw_loss(self) -> None:
        self._loss_plot(self.loss_canvas, [(self.manual_network.loss_history, CYAN)])

    def _draw_depth_loss(self) -> None:
        self._loss_plot(self.depth_chart, [([s.loss for s in track.history], color)
                                          for track, color in zip(self.depth.tracks.values(), CURVE_COLORS)])

    def _loss_plot(self, canvas: tk.Canvas, series: Sequence[tuple[Sequence[float], str]]) -> None:
        pad = 8
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 2 * pad or height <= 2 * pad:
            return
        curves: list[tuple[list[float], str]] = []
        for history, color in series:
            if len(history) >= 2:
                step = max(1, len(history) // (width - 2 * pad))
                points = list(history[::step])
                if (len(history) - 1) % step:
                    points.append(history[-1])
                curves.append((points, color))
        chance = log(2)
        ceiling = max(chance * 1.15, max((max(points) for points, _ in curves), default=0.0) * 1.05)

        def y_of(value: float) -> float:
            return height - pad - (height - 2 * pad) * min(value / ceiling, 1)

        canvas.create_line(pad, y_of(chance), width - pad, y_of(chance), fill=BORDER, dash=(4, 4))
        canvas.create_text(width - pad, y_of(chance) - 3, text="chance", anchor="se", fill=MUTED,
                           font=self._font(8))
        if not curves:
            canvas.create_text(width / 2, height / 2, text="Press Train to watch loss fall",
                               fill=MUTED, font=self._font(9))
            return
        for points, color in curves:
            coords: list[float] = []
            for i, value in enumerate(points):
                coords.extend((pad + (width - 2 * pad) * i / (len(points) - 1), y_of(value)))
            canvas.create_line(*coords, fill=color, width=2, capstyle="round", joinstyle="round")
            x, y = coords[-2], coords[-1]
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline=PANEL, width=2)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--benchmark", action="store_true", help="Run the active-learning comparison and print JSON.")
    modes.add_argument("--depth-benchmark", action="store_true", help="Train matched classifiers for one seed and print JSON.")
    modes.add_argument("--depth-study", action="store_true", help="Run a paired multi-seed study; by default use all datasets.")
    parser.add_argument("--seed", type=int, default=7, help="Seed for data, weights, and sampling.")
    parser.add_argument("--seeds", type=int, help=f"Consecutive seeds for --depth-study (default {DEFAULT_STUDY_SEEDS}).")
    parser.add_argument("--dataset", choices=DATASETS, help="Depth Lab dataset (GUI and single-run default: spirals).")
    parser.add_argument("--comparison", choices=COMPARISONS, help="Depth Lab experiment (default: depth).")
    parser.add_argument("--acquisition", choices=ACQUISITIONS, help="Strategy for the active-learning agent (default: adaptive).")
    parser.add_argument("--budget", type=int, help=f"Active-learning labels per policy (default {DEFAULT_BUDGET}).")
    parser.add_argument("--epochs", type=int, help=f"Depth Lab training epochs per model (default {DEFAULT_DEPTH_EPOCHS}).")
    args = parser.parse_args(argv)
    if (args.depth_benchmark or args.depth_study) and (args.budget is not None or args.acquisition is not None):
        parser.error("--budget and --acquisition apply to the active-learning lab, not depth experiments.")
    if args.benchmark and any(x is not None for x in (args.epochs, args.dataset, args.comparison)):
        parser.error("--epochs, --dataset and --comparison apply to Depth Lab, not --benchmark.")
    if args.seeds is not None and not args.depth_study:
        parser.error("--seeds applies only to --depth-study.")
    budget = DEFAULT_BUDGET if args.budget is None else args.budget
    epochs = DEFAULT_DEPTH_EPOCHS if args.epochs is None else args.epochs
    seeds = DEFAULT_STUDY_SEEDS if args.seeds is None else args.seeds
    dataset, comparison, acquisition = args.dataset or "spirals", args.comparison or "depth", args.acquisition or "adaptive"
    try:
        check_budget(budget)
        check_epochs(epochs)
        if args.depth_study:
            check_seed_count(seeds)
    except ValueError as exc:
        parser.error(str(exc))
    if args.depth_study:
        study = depth_study(args.seed, seeds, epochs, [dataset] if args.dataset else tuple(DATASETS), comparison)
        print(encode_report(study))
    elif args.benchmark:
        mission = ExperimentAgent(args.seed, budget, acquisition)
        while mission.stop_reason is None:
            mission.step()
        print(mission.report_json())
    elif args.depth_benchmark:
        depth = DepthExperiment(args.seed, epochs, dataset, comparison)
        while depth.test_scores is None:
            depth.step()
        print(encode_report(depth.report()))
    else:
        window = tk.Tk()
        Visualizer(window, seed=args.seed, budget=budget, depth_epochs=epochs, dataset=dataset,
                   comparison=comparison, acquisition=acquisition)
        window.mainloop()


if __name__ == "__main__":
    main()
