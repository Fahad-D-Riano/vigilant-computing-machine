import json
import tkinter as tk
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from neural_network_visualizer import (
    AMBER, DEFAULT_CAMERA, SAMPLES, DenseNetwork, DepthExperiment, ExperimentAgent, MissionData,
    Score, SpiralData, Visualizer, XorNetwork, decision_plane, main,
)


class LearningTests(unittest.TestCase):
    def test_training_learns_all_four_xor_inputs(self):
        network = XorNetwork()
        initial_loss, _ = network.metrics()
        for _ in range(1000):
            network.train_epoch()

        loss, correct = network.metrics()
        self.assertLess(loss, initial_loss)
        self.assertEqual(correct, 4)
        for a, b in product((0, 1), repeat=2):
            with self.subTest(a=a, b=b):
                _, probability = network.forward(a, b)
                self.assertAlmostEqual(probability, a ^ b, delta=0.05)


class ExperimentTests(unittest.TestCase):
    def test_partial_final_batch_is_charged_equally_and_uses_only_pool_labels(self):
        mission = ExperimentAgent(seed=7, budget=13)
        pool = set(mission.data.pool)
        validation = {(a, b) for a, b, _ in mission.data.validation}
        test = {(a, b) for a, b, _ in mission.data.test}
        self.assertTrue(pool.isdisjoint(validation | test))
        self.assertTrue(test.isdisjoint(validation))
        self.assertIsNone(mission.test_scores)
        first = mission.step()
        self.assertIsNone(mission.test_scores)
        last = mission.step()
        self.assertLess(len(last.agent.queries), len(first.agent.queries))
        self.assertEqual(mission.stop_reason, "Label budget exhausted")
        scores = mission.test_scores
        assert scores is not None
        for name, track in (("agent", mission.agent), ("random", mission.baseline)):
            with self.subTest(policy=name):
                queries = {(a, b) for a, b, _ in track.labels[len(SAMPLES):]}
                self.assertEqual(len(queries), 13 - len(SAMPLES))
                self.assertTrue(queries <= pool)
                self.assertEqual(len(track.labels), last.labels_used)
                self.assertEqual(track.model.metrics(mission.data.test)[1], scores[name].correct)
        with self.assertRaises(RuntimeError):
            mission.step()

    def test_rejected_experiment_keeps_checkpoint_and_changes_next_plan(self):
        mission = ExperimentAgent(seed=7)
        first = mission.step()
        self.assertTrue(first.agent.accepted)
        mission.step()
        checkpoint = mission.agent.model
        with patch.object(XorNetwork, "train_epoch", autospec=True):
            rejected = mission.step()
        self.assertEqual(rejected.policy, "uncertainty")
        self.assertFalse(rejected.agent.accepted)
        self.assertIs(mission.agent.model, checkpoint)
        retry = mission.step()
        self.assertEqual(retry.policy, "coverage")
        self.assertTrue(set(rejected.agent.queries).isdisjoint(retry.agent.queries))
        self.assertEqual(retry.agent.before, rejected.agent.before)

    def test_headless_report_replays_a_seed_and_rejects_an_impossible_budget(self):
        def replay():
            output = StringIO()
            with redirect_stdout(output):
                main(["--benchmark", "--seed", "7", "--budget", "13"])
            return output.getvalue()

        raw = replay()
        self.assertEqual(raw, replay())
        report = json.loads(raw)
        self.assertEqual(report["labels_used"], 13)
        self.assertEqual(set(report["test"]), {"agent", "random"})
        self.assertEqual(len(report["decisions"]), 2)
        for budget in (3, 133):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                ExperimentAgent(budget=budget)

    def test_test_labels_cannot_change_plans_checkpoints_or_early_stopping(self):
        original = ExperimentAgent(seed=7, budget=100)
        flipped = tuple((a, b, 1 - target) for a, b, target in original.data.test)
        with patch.object(MissionData, "generate", return_value=replace(original.data, test=flipped)):
            altered = ExperimentAgent(seed=7, budget=100)
        for mission in (original, altered):
            while mission.stop_reason is None:
                mission.step()
            self.assertEqual(mission.stop_reason, "Validation goal reached")
            self.assertLess(len(mission.agent.labels), mission.budget)
        self.assertEqual(original.decisions, altered.decisions)
        self.assertEqual(original.agent.score, altered.agent.score)
        scores, inverted = original.test_scores, altered.test_scores
        assert scores is not None and inverted is not None
        for policy, score in scores.items():
            self.assertEqual(score.correct + inverted[policy].correct, score.total)


class DepthTests(unittest.TestCase):
    def test_backprop_matches_numerical_gradients_for_every_weight_and_bias(self):
        model = DenseNetwork((2, 3, 2, 3, 1), seed=5)
        batch = ((-0.7, 0.1, 0), (0.4, -0.5, 1), (0.2, 0.9, 1))
        gradients = model.gradients(batch)
        epsilon = 1e-5
        for layer, derivatives in zip(model.weights, gradients):
            for row, gradient in zip(layer, derivatives):
                for i, analytical in enumerate(gradient):
                    weight = row[i]
                    row[i] = weight + epsilon
                    above = model.metrics(batch)[0]
                    row[i] = weight - epsilon
                    below = model.metrics(batch)[0]
                    row[i] = weight
                    self.assertAlmostEqual(analytical, (above - below) / (2 * epsilon), delta=1e-7)

    def test_adam_retains_momentum_when_the_next_gradient_is_zero(self):
        model = DenseNetwork((2, 1), seed=1)
        row = model.weights[0][0]
        row[:] = [0.0, 0.0, 0.0]
        model.train_batch(((1, -2, 1),))
        first = row[0]
        self.assertAlmostEqual(first, 0.01, places=7)
        self.assertAlmostEqual(row[1], -first, places=7)
        model.train_batch(((0, 0, 1),))
        self.assertAlmostEqual(row[0], 0.01670058, places=7)
        self.assertEqual(model.updates, 2)

    def test_both_optimizers_receive_the_identical_training_batches_in_order(self):
        run = DepthExperiment(seed=11, epochs=1)
        deep, shallow = (track.model for track in run.tracks.values())
        with patch.object(deep, "train_batch", wraps=deep.train_batch) as d, \
                patch.object(shallow, "train_batch", wraps=shallow.train_batch) as s:
            run.step()
        self.assertEqual(d.call_args_list, s.call_args_list)
        seen = [point for call in d.call_args_list for point in call.args[0]]
        self.assertCountEqual(seen, run.data.train)

    def test_equal_budgets_validation_checkpoint_selection_and_sealed_test_set(self):
        original = DepthExperiment(seed=7, epochs=4)
        data = original.data
        splits = [{(a, b) for a, b, _ in split} for split in (data.train, data.validation, data.test)]
        for a, b in ((0, 1), (1, 2), (0, 2)):
            self.assertTrue(splits[a].isdisjoint(splits[b]))
        inverted = tuple((a, b, 1 - y) for a, b, y in data.test)
        with patch.object(SpiralData, "generate", return_value=replace(data, test=inverted)):
            altered = DepthExperiment(seed=7, epochs=4)
        for run in (original, altered):
            for _ in range(run.epoch_limit):
                self.assertIsNone(run.test_scores)
                run.step()
            deep, shallow = (track.model for track in run.tracks.values())
            self.assertEqual(deep.parameter_count, shallow.parameter_count)
            self.assertEqual(deep.updates, shallow.updates)
            self.assertEqual(deep.updates, 4 * len(data.train) // 16)
            for track in run.tracks.values():
                self.assertLess(track.best_epoch, run.epoch)
                best = min(track.history, key=lambda score: score.loss)
                self.assertEqual(Score.measure(track.model, data.validation), best)
                self.assertEqual(track.history[track.best_epoch], best)
            with self.assertRaises(RuntimeError):
                run.step()
        scores, flipped = original.test_scores, altered.test_scores
        assert scores is not None and flipped is not None
        for name in scores:
            self.assertEqual(original.tracks[name].history, altered.tracks[name].history)
            self.assertEqual(scores[name].correct + flipped[name].correct, len(data.test))

    def test_displayed_plane_is_the_learned_class_boundary_inside_the_activation_cube(self):
        for row in ([1.2, -0.8, 0.4, -0.3], [0.0, 2.0, 0.0, 0.5]):
            vertices = decision_plane(row)
            self.assertGreaterEqual(len(vertices), 3)
            for point in vertices:
                self.assertAlmostEqual(sum(x * w for x, w in zip(point, row)) + row[-1], 0.0)
                self.assertLessEqual(max(map(abs, point)), 1.0)
        self.assertFalse(decision_plane([1.0, 0.0, 0.0, 2.0]))

    def test_depth_benchmark_learns_the_spiral_and_reports_unseen_results(self):
        output = StringIO()
        with redirect_stdout(output):
            main(["--depth-benchmark", "--seed", "7", "--epochs", "25"])
        report = json.loads(output.getvalue())
        history = report["models"]["deep"]["validation_by_epoch"]
        self.assertEqual(len(history), 26)
        best = history[report["models"]["deep"]["best_epoch"]]
        self.assertLess(best["loss"], 0.55 * history[0]["loss"])
        self.assertGreaterEqual(best["correct"] / best["total"], 0.80)
        for name in ("deep", "shallow"):
            self.assertEqual(report["test"][name]["total"], report["split_sizes"]["test"])


class VisualizerTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            if "display" not in str(exc).lower():
                raise
            self.skipTest(f"GUI test requires a desktop display: {exc}")
        self.root.withdraw()
        self.app = Visualizer(self.root, depth_epochs=2)
        self.addCleanup(self.app.close)

    def show_window(self):
        self.root.attributes("-alpha", 0)
        self.root.deiconify()
        self.root.update()

    def test_switching_inputs_updates_the_diagram_and_prediction_without_training(self):
        for index, (a, b) in enumerate(product((0, 1), repeat=2)):
            with self.subTest(a=a, b=b):
                self.app.choice.current(index)
                self.app.choice.event_generate("<<ComboboxSelected>>")
                _, probability = self.app.network.forward(a, b)
                labels = {
                    self.app.canvas.itemcget(item, "text")
                    for item in self.app.canvas.find_all()
                    if self.app.canvas.type(item) == "text"
                }
                self.assertIn(f"P(1)\n{probability:.1%}", labels)
                result = self.app.result.cget("text")
                self.assertIn(f"Target: {a ^ b}", result)
                self.assertIn(f"Prediction: {int(probability >= 0.5)}", result)
        self.assertEqual(self.app.network.epoch, 0)

    def test_step_pause_and_reset_control_the_live_training_loop(self):
        initial_result = self.app.result.cget("text")
        self.app.step_button.invoke()
        self.assertEqual(self.app.network.epoch, 1)

        self.app.train_button.invoke()
        self.assertGreater(self.app.network.epoch, 1)
        timer = self.app.timer
        self.assertIn(timer, self.root.tk.call("after", "info"))
        self.app.train_button.invoke()
        self.assertNotIn(timer, self.root.tk.call("after", "info"))
        self.assertTrue(self.app.step_button.instate(["!disabled"]))

        self.app.train_button.invoke()
        timer = self.app.timer
        self.app.reset_button.invoke()
        self.assertNotIn(timer, self.root.tk.call("after", "info"))
        self.assertEqual(self.app.network.epoch, 0)
        self.assertEqual(self.app.result.cget("text"), initial_result)

    def test_every_view_draws_and_network_views_label_the_output(self):
        for view in ("network3d", "surface", "network2d"):
            with self.subTest(view=view):
                self.app.set_view(view)
                self.assertTrue(self.app.canvas.find_withtag("scene"))
                labels = {
                    self.app.canvas.itemcget(item, "text") for item in self.app.canvas.find_withtag("scene")
                    if self.app.canvas.type(item) == "text"
                }
                _, probability = self.app.network.forward(0, 1)
                if view == "surface":
                    self.assertNotIn(f"P(1)\n{probability:.1%}", labels)
                else:
                    self.assertIn(f"P(1)\n{probability:.1%}", labels)

    def test_surface_rises_where_xor_is_one_after_training(self):
        self.app.set_view("surface")
        self.app.advance(1000)
        surface = self.app._surface
        last = len(surface) - 1
        self.assertLess(surface[0][0], 0.1)
        self.assertGreater(surface[0][last], 0.9)
        self.assertGreater(surface[last][0], 0.9)
        self.assertLess(surface[last][last], 0.1)

    def test_drag_rotates_zoom_is_clamped_and_double_click_resets_the_camera(self):
        self.app.set_view("network3d")
        start_yaw = self.app.yaw
        self.app._drag_start(SimpleNamespace(x=10, y=10))
        self.app._drag_move(SimpleNamespace(x=60, y=-1000))
        self.assertAlmostEqual(self.app.yaw, start_yaw + 0.5)
        self.assertEqual(self.app.pitch, -1.3)
        self.app._drag_end(SimpleNamespace(x=60, y=-1000))
        self.assertIsNone(self.app._drag_last)
        for _ in range(30):
            self.app._zoom_by(1.1)
        self.assertEqual(self.app.zoom, 2.5)
        self.app._reset_camera()
        self.assertEqual((self.app.yaw, self.app.pitch, self.app.zoom), DEFAULT_CAMERA)

    def test_signal_pulses_flow_in_2d_and_auto_rotate_sways_the_3d_camera(self):
        self.app.set_view("network2d")
        self.app.frame = 20
        self.app._draw_pulses()
        self.assertTrue(self.app.canvas.find_withtag("pulse"))

        self.app.set_view("network3d")
        yaw = self.app.yaw
        self.app.frame = 0
        with patch.object(self.root, "after", return_value=self.app.anim_timer):
            self.app._animate()
            self.assertNotEqual(self.app.yaw, yaw)
            self.app.autorotate.set(False)
            yaw = self.app.yaw
            self.app._animate()
            self.assertEqual(self.app.yaw, yaw)

    def test_learning_rate_slider_and_reset_control_the_network(self):
        self.app.rate.set(0.5)
        self.app._sync_controls()
        self.assertEqual(self.app.network.learning_rate, 0.5)
        self.app.advance(3)
        self.assertEqual(len(self.app.network.loss_history), 3)
        self.app.reset_button.invoke()
        self.assertEqual(self.app.network.learning_rate, 0.5)
        self.assertEqual(self.app.network.loss_history, [])

    def test_agent_tab_shows_queries_and_restores_the_paused_manual_model(self):
        self.show_window()
        self.app.train_button.invoke()
        manual = self.app.network
        epoch = manual.epoch
        timer = self.app.timer
        self.app.tabs.select(self.app.agent_panel)
        self.root.update()
        self.assertNotIn(timer, self.root.tk.call("after", "info"))
        self.app.step_button.invoke()
        self.assertIs(self.app.network, self.app.mission.agent.model)
        self.assertTrue(self.app.canvas.find_withtag("query"))
        self.assertIn("coverage", self.app.journal.get("1.0", "end").lower())
        self.app.train_button.invoke()
        self.app.tabs.select(self.app.model_panel)
        self.root.update()
        self.assertIsNone(self.app.timer)
        self.assertIs(self.app.network, manual)
        self.assertEqual(self.app.network.epoch, epoch)

    def test_charts_and_controls_fit_at_minimum_window_size(self):
        self.root.geometry("1040x660")
        self.show_window()
        self.app.advance(3)
        self.assertEqual(self.app.rate_label.winfo_width(), self.app.rate_label.winfo_reqwidth())
        self.assertTrue(self.app.loss_canvas.winfo_ismapped())
        canvas = self.app.loss_canvas
        trace = next(item for item in canvas.find_all() if canvas.type(item) == "line" and not canvas.itemcget(item, "dash"))
        coords = canvas.coords(trace)
        self.assertTrue(all(0 <= y <= canvas.winfo_height() for y in coords[1::2]))
        x, y, size = self.app.heat_bounds
        self.assertLessEqual(x + size, self.app.heat.winfo_width())
        self.assertLessEqual(y + size, self.app.heat.winfo_height())

    def test_depth_lab_plots_real_embeddings_and_returns_to_the_manual_model(self):
        self.show_window()
        self.app.autorotate.set(False)
        manual = self.app.network
        self.app.tabs.select(self.app.depth_panel)
        self.root.update()
        canvas = self.app.canvas

        def coords(tag: str) -> list[list[float]]:
            return [canvas.coords(item) for item in canvas.find_withtag(tag)]

        inputs, hidden = coords("raw-input"), coords("embedding")
        self.app.step_button.invoke()
        run = self.app.depth
        count = len(run.data.validation)
        self.assertEqual(len(inputs), count)
        self.assertEqual(len(hidden), count)
        self.assertEqual(inputs, coords("raw-input"))
        self.assertNotEqual(hidden, coords("embedding"))
        errors = sum(canvas.itemcget(item, "outline") == AMBER for item in canvas.find_withtag("embedding"))
        self.assertEqual(errors, count - run.tracks["deep"].history[-1].correct)
        x0, y0, x1, y1 = inputs[-1]
        canvas.event_generate("<ButtonPress-1>", x=round((x0 + x1) / 2), y=round((y0 + y1) / 2))
        canvas.event_generate("<ButtonRelease-1>")
        self.assertEqual(len(canvas.find_withtag("probe-ring")), 2)
        a, b, target = run.data.validation[-1]
        values = run.tracks["deep"].model.activations(a, b)[-2]
        probe = self.app.help_text.cget("text")
        self.assertIn(f"Point {count}  |  class {target}", probe)
        self.assertIn(", ".join(f"{h:+.3f}" for h in values), probe)
        self.assertFalse(self.app.choice.winfo_ismapped())
        self.assertIsNone(run.test_scores)
        self.app.train_button.invoke()
        self.assertIsNotNone(run.test_scores)
        self.assertTrue(self.app.train_button.instate(["disabled"]))
        self.assertIn("Test", self.app.result.cget("text"))
        self.app.reset_button.invoke()
        self.assertEqual(self.app.depth.epoch, 0)
        self.app.tabs.select(self.app.model_panel)
        self.root.update()
        self.assertIs(self.app.network, manual)
        self.assertEqual(manual.epoch, 0)
        self.assertTrue(self.app.choice.winfo_ismapped())

if __name__ == "__main__":
    unittest.main()
