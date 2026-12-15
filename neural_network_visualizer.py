"""Neural Lab: a 3D neural network and a local, budgeted active-learning agent."""

from __future__ import annotations

import argparse
import json
import tkinter as tk
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import cos, exp, hypot, log, pi, sin, tanh
from pathlib import Path
from random import Random
from tkinter import font as tkfont
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import Callable, NamedTuple


Point = tuple[float, float]
Sample = tuple[float, float, int]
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
MANUAL_HINT = "Choose an input pair for its forward pass, or open Experiment agent for a label-budget mission."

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
    def measure(cls, model: XorNetwork, samples: Sequence[Sample]) -> "Score":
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
class Decision:
    number: int
    policy: str
    reason: str
    labels_used: int
    agent: Trial
    baseline: Trial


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

    def __init__(self, seed: int = 7, budget: int = DEFAULT_BUDGET) -> None:
        check_budget(budget)
        self.seed, self.budget = seed, budget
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
        last = self.decisions[-1].agent
        gain = (last.before.loss - last.candidate.loss) / last.before.loss if last.before.loss else 0.0
        if not last.accepted:
            return "coverage", "The last challenger did not improve validation loss. Search uncovered regions."
        if gain < 0.03:
            return "coverage", f"Validation loss improved by only {gain:.1%}. Look for gaps in coverage."
        return "uncertainty", f"Validation loss fell by {gain:.1%}. Probe uncertain predictions near P(1) = 0.5."

    def _select(self, policy: str, count: int) -> list[Point]:
        def distance(p: Point, q: Point) -> float:
            return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2

        known = [(a, b) for a, b, _ in self.agent.labels]
        nearest = {p: min(distance(p, q) for q in known) for p in self.agent.pool}
        weights: dict[Point, float] = {}
        if policy == "uncertainty":
            for p in nearest:
                probability = self.agent.model.forward(*p)[1]
                uncertainty = 1 - abs(2 * probability - 1)
                weights[p] = 0.1 + uncertainty**4
        chosen: list[Point] = []
        for _ in range(count):
            point = max(nearest, key=lambda p: nearest[p] ** 0.5 * weights.get(p, 1.0))
            chosen.append(point)
            del nearest[point]
            for p in nearest:
                nearest[p] = min(nearest[p], distance(p, point))
        return chosen

    def step(self) -> Decision:
        if self.stop_reason is not None:
            raise RuntimeError(f"Mission already finished: {self.stop_reason}.")
        count = min(BATCH_SIZE, self.budget - len(self.agent.labels))
        policy, reason = self._plan()
        number = len(self.decisions) + 1
        shuffle_seed = self.seed + number
        trial = self.agent.challenge(self._select(policy, count), shuffle_seed)
        control = self.baseline.challenge(self._random.sample(self.baseline.pool, count), shuffle_seed)
        decision = Decision(number, policy, reason, len(self.agent.labels), trial, control)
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
            "benchmark": "continuous-xor-active-learning-v1", "seed": self.seed,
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
        return json.dumps(self.report(), indent=2, allow_nan=False)


class Visualizer:
    def __init__(self, root: tk.Tk, *, seed: int = 7, budget: int = DEFAULT_BUDGET) -> None:
        self.root = root
        self.manual_network = XorNetwork()
        self.mission = ExperimentAgent(seed, budget)
        self.agent_mode: bool = False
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
    def network(self) -> XorNetwork:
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
        tk.Label(title, text="Train by hand, or watch an agent choose its own examples.",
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
        tk.Label(bar, text="Input pair", bg=PANEL, fg=MUTED, font=self._font(9)).pack(side="left", padx=(0, 8))
        self.choice = ttk.Combobox(bar, width=6, state="readonly", values=[f"{a}, {b}" for a, b, _ in SAMPLES])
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

        body = tk.Frame(outer, bg=BG)
        body.pack(fill="both", expand=True, pady=(16, 0))
        self.tabs = ttk.Notebook(body, style="Lab.TNotebook")
        self.tabs.pack(side="right", fill="y", padx=(16, 0))
        self.model_panel = tk.Frame(self.tabs, bg=BG)
        self.model_panel.columnconfigure(0, weight=1)
        self.model_panel.rowconfigure(0, weight=2)
        self.model_panel.rowconfigure(1, weight=1)
        self.agent_panel = tk.Frame(self.tabs, bg=PANEL, padx=10, pady=8)
        self.tabs.add(self.model_panel, text="Model")
        self.tabs.add(self.agent_panel, text="Experiment agent")
        network_card = self._card(body, "NETWORK")
        network_card.pack(side="left", fill="both", expand=True)
        tools = tk.Frame(network_card, bg=PANEL)
        tools.pack(fill="x", padx=14, pady=(0, 8))
        self.view_buttons: dict[str, ttk.Button] = {}
        for key, name in VIEWS:
            button = ttk.Button(tools, text=name, style="Seg.TButton", command=lambda view=key: self.set_view(view))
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
        self.model_panel.bind("<Map>", lambda _: self._change_lab(False))
        self.agent_panel.bind("<Map>", lambda _: self._change_lab(True))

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
                                f"{trial.before.loss:.3f} -> {trial.candidate.loss:.3f}.\n\n")
        self.journal.insert("end", "Start: both policies share the same four corner labels and initial weights.")
        self.journal.configure(state="disabled")
        self.journal.yview_moveto(0)

    def _save_report(self) -> None:
        name = filedialog.asksaveasfilename(parent=self.root, title="Save experiment evidence",
                                            defaultextension=".json", filetypes=[("JSON report", "*.json")],
                                            initialfile=f"neural-lab-seed-{self.mission.seed}.json")
        if name:
            try:
                Path(name).write_text(self.mission.report_json() + "\n", encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("Could not save report", str(exc), parent=self.root)

    def _change_lab(self, agent_mode: bool) -> None:
        if agent_mode == self.agent_mode:
            return
        self.agent_mode = agent_mode
        self.pause()
        if agent_mode:
            self.manual_view = self.view
            self.sliders.pack_forget()
            self.help_text.configure(text="Showing the retained model. Surface dots are acquired labels; gold rings mark the latest batch.")
        else:
            self.sliders.pack(side="left")
            self.help_text.configure(text=MANUAL_HINT)
        self.set_view("surface" if agent_mode else self.manual_view)

    def _epochs_per_frame(self) -> int:
        return max(1, round(self.speed.get()))

    def _sync_controls(self) -> None:
        self.manual_network.learning_rate = self.rate.get()
        self.speed_label.configure(text=f"{self._epochs_per_frame()} epochs/tick")
        self.rate_label.configure(text=f"{self.rate.get():.2f}")

    def advance(self, epochs: int = 1) -> None:
        if self.agent_mode:
            raise RuntimeError("Use a mission decision to change the agent's checkpoint.")
        for _ in range(epochs):
            self.manual_network.train_epoch()
        self.refresh()

    def _step(self) -> None:
        if self.agent_mode:
            self.mission.step()
            self._update_journal()
            self.refresh()
            if self.mission.stop_reason is not None:
                self.pause()
        else:
            self.advance()

    def _set_run_controls(self, running: bool) -> None:
        done = self.agent_mode and self.mission.stop_reason is not None
        start = "Run agent" if self.agent_mode else "\u25b6  Train"
        self.train_button.configure(text="\u275a\u275a  Pause" if running else start, state="disabled" if done else "normal")
        self.step_button.configure(text="Next decision" if self.agent_mode else "Step",
                                   state="disabled" if running or done else "normal")
        self.reset_button.configure(text="New mission" if self.agent_mode else "Reset")

    def toggle_training(self) -> None:
        if self.timer is not None:
            self.pause()
        else:
            self._set_run_controls(True)
            self._tick()

    def _tick(self) -> None:
        self.timer = None
        if self.agent_mode:
            self._step()
            if self.mission.stop_reason is not None:
                return
        else:
            self.advance(self._epochs_per_frame())
        self.timer = self.root.after(750 if self.agent_mode else 60, self._tick)

    def pause(self) -> None:
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self._set_run_controls(False)

    def reset(self) -> None:
        if self.agent_mode:
            self.mission = ExperimentAgent(self.mission.seed, self.mission.budget)
            self._update_journal()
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
        self.view = view
        for key, button in self.view_buttons.items():
            button.configure(style="Active.Seg.TButton" if key == view else "Seg.TButton")
        self.hint.configure(text="" if view == "network2d" else "Drag to rotate, scroll to zoom")
        self.canvas.delete("all")
        if view == "network2d":
            self._draw_grid()
        self.refresh()

    def _drag_start(self, event: tk.Event) -> None:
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
        a, b, target = SAMPLES[self.choice.current()]
        hidden, probability = self.network.forward(a, b)
        self._scene = (a, b, hidden, probability)
        if self.view == "surface":
            self._surface = self._sample_surface()
        self._draw_scene()
        if self.agent_mode:
            score = self.mission.agent.score
        else:
            self._update_heatmap(a, b)
            self._draw_loss()
            score = Score.measure(self.network, SAMPLES)
        self.epoch_value.configure(text=f"{self.network.epoch:,}")
        self.loss_value.configure(text=f"{score.loss:.4f}")
        self.accuracy_value.configure(text=f"{score.correct}/{score.total}", fg=GREEN if score.correct == score.total else TEXT)
        prediction = int(probability >= 0.5)
        self.result.configure(
            text=f"{a} XOR {b}     Target: {target}     Prediction: {prediction}     P(1): {probability:.1%}",
            fg=GREEN if prediction == target else AMBER,
        )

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
            if self.autorotate.get() and self._drag_last is None:
                # Integrates to a gentle left-right sway so the layers keep reading left to right.
                self.yaw += SWAY_SPEED * cos(self.frame * 0.015)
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

    def _projector(self, width: int, height: int, span_x: float, span_y: float) -> tuple[Callable[..., Projected], float]:
        unit = min(width / span_x, height / span_y) * self.zoom
        cos_y, sin_y = cos(self.yaw), sin(self.yaw)
        cos_p, sin_p = cos(self.pitch), sin(self.pitch)

        def project(x: float, y: float, z: float) -> Projected:
            turned_x = x * cos_y + z * sin_y
            turned_z = -x * sin_y + z * cos_y
            screen_up = y * cos_p + turned_z * sin_p
            depth = turned_z * cos_p - y * sin_p
            perspective = CAMERA_DISTANCE / (CAMERA_DISTANCE + depth)
            return Projected(width / 2 + turned_x * unit * perspective, height / 2 - screen_up * unit * perspective,
                             perspective * unit, depth)

        return project, unit

    def _render_3d(self) -> None:
        """Redraw the whole 3D scene back to front, because the camera moves every frame."""
        if self._scene is None:
            return
        self.canvas.delete("scene", "pulse")
        width, height = self._canvas_size()
        if self.view == "surface":
            project, unit = self._projector(width, height, 3.8, 3.4)
            self._render_surface(project)
        else:
            project, unit = self._projector(width, height, 5.4, 3.4)
            self._render_network_3d(project, unit)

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
        if self.agent_mode and self.mission.decisions:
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
        if not self.agent_mode:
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
        canvas, pad = self.loss_canvas, 8
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width <= 2 * pad or height <= 2 * pad:
            return
        history = self.network.loss_history
        chance = log(2)
        ceiling = max(chance * 1.15, history[0] * 1.05 if history else 0)

        def y_of(value: float) -> float:
            return height - pad - (height - 2 * pad) * min(value / ceiling, 1)

        canvas.create_line(pad, y_of(chance), width - pad, y_of(chance), fill=BORDER, dash=(4, 4))
        canvas.create_text(width - pad, y_of(chance) - 3, text="chance", anchor="se", fill=MUTED,
                           font=self._font(8))
        if len(history) < 2:
            canvas.create_text(width / 2, height / 2, text="Press Train to watch loss fall",
                               fill=MUTED, font=self._font(9))
            return
        step = max(1, len(history) // (width - 2 * pad))
        points = history[::step]
        if (len(history) - 1) % step:
            points.append(history[-1])
        coords: list[float] = []
        for i, value in enumerate(points):
            coords += [pad + (width - 2 * pad) * i / (len(points) - 1), y_of(value)]
        canvas.create_line(*coords, fill=CYAN, width=2, capstyle="round", joinstyle="round")
        x, y = coords[-2], coords[-1]
        canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=CYAN, outline=PANEL, width=2)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="Run both policies without opening a window and print JSON.")
    parser.add_argument("--seed", type=int, default=7, help="Mission seed for data splits, weights and sampling.")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="Total labels per policy, including the four corners.")
    args = parser.parse_args(argv)
    try:
        check_budget(args.budget)
    except ValueError as exc:
        parser.error(str(exc))
    if args.benchmark:
        mission = ExperimentAgent(args.seed, args.budget)
        while mission.stop_reason is None:
            mission.step()
        print(mission.report_json())
    else:
        window = tk.Tk()
        Visualizer(window, seed=args.seed, budget=args.budget)
        window.mainloop()


if __name__ == "__main__":
    main()
