from __future__ import annotations

import contextlib
import itertools
import json
import os
import time
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest import mock

try:
    import gi

    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gdk, GLib, Gtk, Pango
except (ImportError, ValueError) as exc:
    Gtk = None
    Gdk = None
    GLib = None
    GTK_ERROR = str(exc)
else:
    GTK_ERROR = ""

if Gtk is not None and Gdk.Display.get_default() is not None:
    from llm_model_tester import window
    from llm_model_tester.api import CHAT_COMPLETIONS, RESPONSES, DiscoveredModel, StreamResult
    from llm_model_tester.reasoning import (
        CATALOG_REVISION, PROMPTS, ReasoningAttempt, ReasoningOverride,
        ReasoningProgress, ReasoningVariant, reasoning_preset_controls, reasoning_variants,
        summarize_reasoning,
    )
    from llm_model_tester.fingerprint import DetectionProgress
    from llm_model_tester.profiles import LastConfig, Profile, SessionKeyStore
    from llm_model_tester.runner import Progress, RunRecord
    from tests.mock_server import start_server
    from tests.test_fingerprint import ModelDetection
    from tests.test_fingerprint import parsed, scored_round

    GTK_AVAILABLE = True
else:
    window = None
    GTK_AVAILABLE = False
    if not GTK_ERROR:
        GTK_ERROR = "no GTK display is available"

_ids = itertools.count()

AUTH_TEXT = (
    "Stopped: the endpoint rejected the API key or its permissions (401 or 403). "
    "Check the key and access for this endpoint in Setup, then try again."
)
URL_ERROR = "Base URL must start with http:// or https:// and include a host."
KEY_REQUIRED = "Enter an API key for fingerprint detection."
NO_MODELS = "Select at least one model in Models."
FETCH_MODELS = "Fetch models, then select at least one."
NO_PROMPT = "Enter a prompt."
CHECKING_KEYS = "Checking saved API keys…"
FETCHING_MODELS = "Fetching models…"
ACTIVE_QUEUE = "A test is running. Stop it or wait for it to finish."
FINGERPRINT_HINT = (
    "Compares number sequences from each selected model with a fixed fingerprint library. "
    "It suggests candidates, not a verified identity."
)
SPEED_HINT = (
    "Repeats one prompt to measure how quickly responses start and stream. "
    "It does not judge answer quality."
)
FINGERPRINT_KEY_HINT = (
    "Required for fingerprint detection. Use the key supplied with this endpoint."
)
SPEED_KEY_HINT = (
    "Optional for speed comparison if this endpoint accepts requests without a key."
)
NO_MATCH = "No models match this filter. Clear the filter to see all models."


def make_profiles() -> list[Profile]:
    return [
        Profile("a" * 32, "First", "https://first.test/v1"),
        Profile("b" * 32, "Second", "https://second.test/v1"),
    ]


class FakeState:
    def __init__(self, profiles: list[Profile], config: LastConfig | None = None) -> None:
        self.profiles = list(profiles)
        self.config = config or LastConfig()

    def load_profiles(self):
        return list(self.profiles), None

    def save_profiles(self, profiles: list[Profile]) -> None:
        self.profiles = list(profiles)

    def load_config(self) -> LastConfig:
        return self.config

    def save_config(self, config: LastConfig) -> None:
        self.config = config


def stream_result(
    status: str = "ok",
    *,
    error: str | None = None,
    http_status: int | None = 200,
    first_byte_ms: float | None = 80.0,
    ttft_ms: float | None = 100.0,
    total_ms: float = 500.0,
    tps: float | None = 6.0,
    gap_p95_ms: float | None = 20.0,
) -> StreamResult:
    return StreamResult(
        status=status,
        first_byte_ms=first_byte_ms,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        tokens=3 if status == "ok" else None,
        tps=tps if status == "ok" else None,
        decode_tps=tps if status == "ok" else None,
        gaps_ms=[],
        gap_p50_ms=gap_p95_ms,
        gap_p95_ms=gap_p95_ms,
        gap_max_ms=gap_p95_ms,
        content="Hello" if status == "ok" else "",
        reasoning="",
        finish_reason="stop" if status == "ok" else None,
        http_status=http_status,
        error=error,
    )


def no_score_round(index: int = 2, error: str | None = None) -> dict:
    value = {
        "index": index,
        "samples": [],
        "analysis": {
            "used_outputs": 0,
            "evidence": {"label": "Not scored", "reason": "No outputs."},
            "results": [],
        },
    }
    if error is not None:
        value["error"] = error
    return value


class FakeFingerprintSession:
    instances: list["FakeFingerprintSession"] = []

    def __init__(self, *args) -> None:
        self.args = args
        self.started = False
        self.stopping = False
        FakeFingerprintSession.instances.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopping = True


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class UITestCase(unittest.TestCase):
    def patches(self, state: FakeState, **overrides):
        values = {
            "load_profiles": state.load_profiles,
            "save_profiles": state.save_profiles,
            "load_config": state.load_config,
            "save_config": state.save_config,
            "make_key_store": SessionKeyStore,
        }
        values.update(overrides)
        return mock.patch.multiple(window, **values)

    @staticmethod
    def buffer_text(buffer) -> str:
        return buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True)

    @staticmethod
    def scroll_child(scroller):
        child = scroller.get_child()
        return child.get_child() if isinstance(child, Gtk.Viewport) else child

    def patch_worker(self, win):
        patcher = mock.patch.object(win, "_run_worker")
        worker = patcher.start()
        self.addCleanup(patcher.stop)
        return worker

    def make_window(self, state: FakeState):
        app = Gtk.Application(
            application_id=f"com.devbulk.LlmModelTesterTest{next(_ids)}"
        )
        app.register(None)
        win = window.MainWindow(application=app)
        self.addCleanup(self._dispose_window, win)
        return app, win

    @staticmethod
    def _dispose_window(win) -> None:
        for name in ("_capability_dialog", "_replacement_dialog"):
            dialog = getattr(win, name, None)
            if dialog is not None:
                dialog.close()
        with contextlib.suppress(Exception):
            win.destroy()

    def pump_until(self, predicate, description: str, timeout: float = 10.0) -> None:
        context = GLib.MainContext.default()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            while context.pending():
                context.iteration(False)
            if predicate():
                return
            time.sleep(0.01)
        self.fail(f"Timed out waiting for {description}")

    def patched_window(self, state: FakeState):
        patcher = self.patches(state)
        patcher.start()
        self.addCleanup(patcher.stop)
        return self.make_window(state)

    def ready_window(
        self,
        *,
        mode: str = "latency",
        key: str | None = "stored-key",
        prompt: str = "Hi",
        config: LastConfig | None = None,
    ):
        if config is None:
            config = LastConfig(profile_id="a" * 32, test_type="latency", prompt=prompt)
        state = FakeState(make_profiles(), config)
        _app, win = self.patched_window(state)
        detector = mock.patch.object(window, "detector_problem", return_value=None)
        detector.start()
        self.addCleanup(detector.stop)
        win._handle_keys_loaded(({}, None))
        win._rebuild_models(["model-a", "model-b"])
        for box in win._model_checkboxes:
            box.set_active(True)
        win._base_entry.set_text("https://first.test/v1")
        if key is not None:
            win._keys[win._current_profile.id] = key
            win._show_key_status()
            win._sync_connection_readiness()
        win._test_type.set_selected(next(i for i, (value, _) in enumerate(window.TEST_OPTIONS) if value == mode))
        win._prompt_view.get_buffer().set_text(prompt)
        win._update_controls()
        return win

    @contextlib.contextmanager
    def accessible_calls(self):
        calls = []
        original = Gtk.Widget.update_property

        def record(widget, properties, values):
            calls.append((widget, tuple(properties), tuple(values)))
            return original(widget, properties, values)

        with mock.patch.object(Gtk.Widget, "update_property", record):
            yield calls

    @staticmethod
    def accessible_value(calls, widget, prop):
        value = None
        for target, properties, values in calls:
            if target is widget:
                for item, item_value in zip(properties, values):
                    if item == prop:
                        value = item_value
        return value

    def find_widget(self, root, predicate):
        if predicate(root):
            return root
        child = root.get_first_child()
        while child is not None:
            found = self.find_widget(child, predicate)
            if found is not None:
                return found
            child = child.get_next_sibling()
        return None

    def find_label(self, root, text: str):
        return self.find_widget(
            root,
            lambda widget: isinstance(widget, Gtk.Label) and widget.get_text() == text,
        )

    def descendants(self, root):
        result = [root]
        child = root.get_first_child()
        while child is not None:
            result.extend(self.descendants(child))
            child = child.get_next_sibling()
        return result

    @staticmethod
    def ancestors(widget):
        node = widget.get_parent()
        while node is not None:
            yield node
            node = node.get_parent()

    def open_replacement(self, win):
        win._start_button.emit("clicked")
        return win._replacement_dialog

    def answer_replacement(self, dialog, accepted) -> None:
        (dialog.replace_button if accepted else dialog.cancel_button).emit("clicked")

    def preview_text(self, dialog):
        return "\n".join(widget.get_text() for widget in self.descendants(dialog.current_preview)
                         if isinstance(widget, Gtk.Label))

    def review_rows(self, dialog):
        grid = dialog.current_preview
        self.assertIsInstance(grid, Gtk.Grid)
        self.assertEqual(tuple(grid.get_child_at(column, 0).get_text() for column in range(3)),
                         ("Setting", "Original", "Current"))
        rows = {}
        index = 1
        while grid.get_child_at(0, index) is not None and grid.get_child_at(1, index) is not None:
            cells = tuple(grid.get_child_at(column, index).get_text() for column in range(3))
            rows[cells[0]] = cells[1:]
            index += 1
        return rows

    def answer_reset(self, win, dialog, choice):
        captured = []
        def choose(alert, parent, cancellable, callback):
            captured.append((alert, callback, parent))
        with mock.patch.object(Gtk.AlertDialog, "choose", choose):
            dialog.remove_button.emit("clicked")
        self.assertEqual(len(captured), 1)
        alert, callback, parent = captured[0]
        self.assertIs(parent, dialog)
        self.assertEqual(list(alert.get_buttons()), ["Cancel", "Reset"])
        self.assertEqual(alert.get_cancel_button(), 0)
        self.assertEqual(alert.get_default_button(), 0)
        self.assertIn("exact profile, endpoint, protocol, and model scope", alert.get_detail())
        self.assertIn("Automatic controls will be used next", alert.get_detail())
        with mock.patch.object(Gtk.AlertDialog, "choose_finish", return_value=choice):
            callback(alert, mock.Mock())

    def render_detection(self, win, result: ModelDetection) -> str:
        win._detection_results = [result]
        win._rebuild_fingerprints()
        row = win._fp_list.get_row_at_index(0)
        win._on_detection_selected(win._fp_list, row)
        return self.buffer_text(win._fp_detail_buffer)


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class WindowConfigTests(UITestCase):
    def test_restored_valid_profile_waits_collapsed_for_keys(self) -> None:
        state = FakeState(make_profiles(), LastConfig(profile_id="a" * 32))
        _app, win = self.patched_window(state)
        self.assertFalse(win._connection_expander.get_expanded())
        self.assertEqual(win._start_requirement(), CHECKING_KEYS)
        self.assertFalse(win._start_button.get_sensitive())
        win._handle_keys_loaded(({win._current_profile.id: "saved-key"}, None))
        self.assertFalse(win._connection_expander.get_expanded())

    def test_restart_restores_profile_test_type_fields_and_models(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._test_type.set_selected(0)
            win._on_test_type_selected(win._test_type, None)
            win._runs_spin.set_value(7)
            win._max_tokens_spin.set_value(512)
            win._stall_spin.set_value(45)
            win._duration_spin.set_value(240)
            win._usage_check.set_active(False)
            win._rounds_spin.set_value(3)
            win._detection_timeout_spin.set_value(90)
            win._prompt_view.get_buffer().set_text("Restored prompt")
            win._profile_dropdown.set_selected(1)
            win._rebuild_models(["model-a", "model-b"])
            win._model_checkboxes[1].set_active(True)
            win._save_config()
            win.destroy()

            self.assertEqual(state.config.profile_id, "b" * 32)
            self.assertEqual(state.config.test_type, "fingerprints")
            self.assertEqual(state.config.selected_models, ("model-b",))

            _app2, win2 = self.make_window(state)
            self.assertEqual(win2._test_type.get_selected(), 0)
            self.assertEqual(win2._runs_spin.get_value_as_int(), 7)
            self.assertEqual(win2._max_tokens_spin.get_value_as_int(), 512)
            self.assertEqual(win2._stall_spin.get_value_as_int(), 45)
            self.assertEqual(win2._duration_spin.get_value_as_int(), 240)
            self.assertFalse(win2._usage_check.get_active())
            self.assertEqual(win2._rounds_spin.get_value_as_int(), 3)
            self.assertEqual(win2._detection_timeout_spin.get_value_as_int(), 90)
            buffer = win2._prompt_view.get_buffer()
            self.assertEqual(
                buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True),
                "Restored prompt",
            )
            self.assertEqual(win2._current_profile.id, "b" * 32)
            self.assertEqual(win2._connection_status.get_text(), "")
            self.assertFalse(win2._connection_status.get_visible())
            self.assertIn("Last configuration restored.", win2._profile_caption.get_text())
            self.assertNotIn("Last configuration restored.", win2._key_status.get_text())
            win2._rebuild_models(["model-a", "model-b"])
            self.assertEqual(win2._checked_models(), ["model-b"])
            win2.destroy()

    def test_missing_saved_profile_falls_back_to_first(self) -> None:
        state = FakeState(make_profiles(), LastConfig(profile_id="f" * 32))
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertEqual(win._current_profile.id, "a" * 32)
            self.assertEqual(win._connection_status.get_text(), "")
            self.assertFalse(win._connection_status.get_visible())
            self.assertIn(
                "Last configuration restored; the saved profile no longer exists.",
                win._profile_caption.get_text(),
            )
            self.assertNotIn(
                "Last configuration restored",
                win._key_status.get_text(),
            )
            win.destroy()

    def test_restored_note_clears_after_first_commit(self) -> None:
        state = FakeState(make_profiles(), LastConfig(profile_id="a" * 32))
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertIn("Last configuration restored.", win._profile_caption.get_text())
            self.assertTrue(win._commit_current_profile())
            self.assertNotIn("Last configuration restored.", win._profile_caption.get_text())
            self.assertEqual(win._restored_note, "")
            win.destroy()

    def test_absent_config_file_starts_with_defaults_without_a_message(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertEqual(win._current_profile.id, "a" * 32)
            self.assertEqual(win._connection_status.get_text(), "")
            self.assertEqual(win._test_type.get_selected(), 0)
            self.assertEqual(win._test_type_value(), "fingerprints")
            win.destroy()

    def test_editing_before_fetch_preserves_saved_models(self) -> None:
        state = FakeState(
            make_profiles(),
            LastConfig(profile_id="a" * 32, selected_models=("model-b",)),
        )
        with self.patches(state):
            _app, win = self.make_window(state)
            win._prompt_view.get_buffer().set_text("Edited before fetching")
            win._save_config()
            self.assertEqual(state.config.selected_models, ("model-b",))
            win.destroy()

    def test_missing_saved_profile_warns_even_with_profile_messages(self) -> None:
        state = FakeState(make_profiles(), LastConfig(profile_id="f" * 32))

        def load_with_warning():
            return list(state.profiles), "Profiles file was corrupt; backed up."

        with self.patches(state, load_profiles=load_with_warning):
            _app, win = self.make_window(state)
            self.assertEqual(
                win._connection_status.get_text(),
                "Profiles file was corrupt; backed up.",
            )
            self.assertIn(
                "Last configuration restored; the saved profile no longer exists.",
                win._profile_caption.get_text(),
            )
            self.assertEqual(win._current_profile.id, "a" * 32)
            win.destroy()

    def test_single_model_fetch_does_not_override_matched_saved_choice(self) -> None:
        state = FakeState(
            make_profiles(),
            LastConfig(profile_id="a" * 32, selected_models=("model-b",)),
        )
        with self.patches(state):
            _app, win = self.make_window(state)
            win._rebuild_models(["model-b"])
            self.assertEqual(win._checked_models(), ["model-b"])
            win.destroy()

    def test_save_failure_is_reported_without_crashing(self) -> None:
        state = FakeState(make_profiles())

        def fail(_config: LastConfig) -> None:
            raise OSError("disk full")

        with self.patches(state, save_config=fail):
            _app, win = self.make_window(state)
            self.assertFalse(win._save_config())
            self.assertEqual(
                win._connection_status.get_text(),
                "Could not save settings: disk full",
            )
            win.destroy()

    def test_config_save_returns_true_on_success(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertTrue(win._save_config())
            win.destroy()

    def test_protocol_selection_persists_and_disables_usage(self) -> None:
        state = FakeState(make_profiles())
        _app, win = self.patched_window(state)
        win._handle_keys_loaded(({}, None))
        model = win._protocol_dropdown.get_model()
        self.assertEqual(
            [model.get_string(index) for index in range(model.get_n_items())],
            ["Chat Completions", "Responses"],
        )
        self.assertTrue(win._usage_check.get_sensitive())
        win._protocol_dropdown.set_selected(1)
        self.assertEqual(state.profiles[0].protocol, "openai-responses")
        self.assertFalse(win._usage_check.get_sensitive())
        self.assertEqual(
            win._usage_caption.get_text(), "Responses always reports token usage."
        )
        win._protocol_dropdown.set_selected(0)
        self.assertEqual(state.profiles[0].protocol, "chat-completions")
        self.assertTrue(win._usage_check.get_sensitive())
        self.assertEqual(
            win._usage_caption.get_text(),
            "Needed for reported token counts and tokens/s.",
        )

    def test_protocol_selection_reaches_fingerprint_detection(self) -> None:
        state = FakeState(make_profiles())
        _app, win = self.patched_window(state)
        detector = mock.patch.object(window, "detector_problem", return_value=None)
        detector.start()
        self.addCleanup(detector.stop)
        win._handle_keys_loaded(({}, None))
        win._rebuild_models(["model-a"])
        for box in win._model_checkboxes:
            box.set_active(True)
        win._base_entry.set_text("https://first.test/v1")
        win._keys[win._current_profile.id] = "stored-key"
        win._show_key_status()
        win._test_type.set_selected(0)
        win._protocol_dropdown.set_selected(1)
        win._update_controls()
        captured = []

        class Session(FakeFingerprintSession):
            def __init__(self, *args):
                captured.append(args[3])
                super().__init__(*args)

        with mock.patch.object(window, "FingerprintSession", Session):
            win._begin_selected_test()
        self.assertEqual(captured[0].protocol, "openai-responses")
        self.assertEqual(
            win._snapshots["fingerprints"].settings[0], ("Protocol", "Responses")
        )


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ModeTests(UITestCase):
    def test_mode_indices_are_fingerprints_zero_and_latency_one(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._test_type.set_selected(0)
            self.assertEqual(win._test_type_value(), "fingerprints")
            win._test_type.set_selected(1)
            self.assertEqual(win._test_type_value(), "latency")
            win.destroy()

    def test_fingerprint_mode_controls_copy(self) -> None:
        win = self.ready_window(mode="fingerprints")
        self.assertEqual(win._test_stack.get_visible_child_name(), "fingerprints")
        self.assertEqual(win._start_button.get_label(), "Start fingerprint detection")
        self.assertEqual(win._mode_hint.get_text(), FINGERPRINT_HINT)
        self.assertEqual(win._key_status.get_text(), "Key stored securely.")
        self.assertNotIn("Required for fingerprint detection", win._key_status.get_text())
        self.assertEqual(
            win._key_entry.get_property("placeholder-text"),
            "Required for fingerprint detection",
        )
        self.assertEqual(
            win._stop_button.get_tooltip_text(),
            "Stop the detector and keep completed models.",
        )

    def test_speed_mode_controls_copy(self) -> None:
        win = self.ready_window(mode="latency")
        self.assertEqual(win._test_stack.get_visible_child_name(), "latency")
        self.assertEqual(win._start_button.get_label(), "Start speed comparison")
        self.assertEqual(win._mode_hint.get_text(), SPEED_HINT)
        self.assertEqual(win._key_status.get_text(), "Key stored securely.")
        self.assertNotIn("Required for fingerprint detection", win._key_status.get_text())
        self.assertEqual(
            win._key_entry.get_property("placeholder-text"), "Optional for local servers"
        )
        self.assertEqual(
            win._stop_button.get_tooltip_text(),
            "Stop after the current stream chunk.",
        )

    def test_key_status_combines_fingerprint_requirement_and_effective_key(self) -> None:
        win = self.ready_window(mode="fingerprints", key=None)
        self.assertEqual(
            win._key_status.get_text(),
            "No stored key. Required for fingerprint detection.",
        )

        win._key_entry.set_text("typed-key")
        self.assertEqual(win._key_status.get_text(), "No stored key.")
        win._test_type.set_selected(1)
        self.assertEqual(win._key_status.get_text(), "No stored key.")
        win._test_type.set_selected(0)
        self.assertEqual(win._key_status.get_text(), "No stored key.")

        win._key_entry.set_text("")
        self.assertEqual(
            win._key_status.get_text(),
            "No stored key. Required for fingerprint detection.",
        )

        win._key_warning = "Keyring unavailable"
        win._show_key_status()
        self.assertEqual(
            win._key_status.get_text(),
            "Keyring unavailable; keys are kept for this session only. "
            "Required for fingerprint detection.",
        )
        win._test_type.set_selected(1)
        self.assertEqual(
            win._key_status.get_text(),
            "Keyring unavailable; keys are kept for this session only.",
        )

    def test_restore_explicit_latency_selects_speed_mode(self) -> None:
        state = FakeState(
            make_profiles(), LastConfig(profile_id="a" * 32, test_type="latency")
        )
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertEqual(win._test_type.get_selected(), 1)
            self.assertEqual(win._test_type_value(), "latency")
            self.assertEqual(win._test_stack.get_visible_child_name(), "latency")
            self.assertEqual(win._start_button.get_label(), "Start speed comparison")
            win.destroy()


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ReadinessTests(UITestCase):
    def test_forgetting_stored_fingerprint_key_opens_connection(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._load_profile_fields(win._current_profile)
        self.assertFalse(win._connection_expander.get_expanded())
        self.assertEqual(win._key_entry.get_text(), "")
        with mock.patch.object(win._key_mutations, "clear"):
            win._on_forget_key(win._forget_button)
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertEqual(win._start_requirement(), KEY_REQUIRED)
        self.assertFalse(win._start_button.get_sensitive())

    def test_successful_fetch_keeps_missing_fingerprint_key_recoverable(self) -> None:
        win = self.ready_window(mode="fingerprints", key=None)
        with mock.patch.object(window.GLib, "idle_add") as idle:
            win._handle_models_ok([DiscoveredModel("available")], win._discovery_scope())
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertFalse(win._fetch_focus_hint)
        self.assertEqual(win._checked_models(), ["available"])
        self.assertEqual(win._start_requirement(), KEY_REQUIRED)
        self.assertNotIn("Focus moved", win._models_status.get_text())
        idle.assert_not_called()

    def test_missing_fingerprint_key_expands_only_after_loading(self) -> None:
        _app, win = self.patched_window(FakeState(make_profiles()))
        self.assertFalse(win._connection_expander.get_expanded())
        win._on_test_type_selected(win._test_type, None)
        self.assertFalse(win._connection_expander.get_expanded())
        win._handle_keys_loaded(({}, None))
        self.assertTrue(win._connection_expander.get_expanded())
        win._key_entry.set_text("typed-key")
        self.assertTrue(win._connection_expander.get_expanded())
        win._sync_connection_readiness(restoring=True)
        self.assertFalse(win._connection_expander.get_expanded())
        win._key_entry.set_text("")
        self.assertTrue(win._connection_expander.get_expanded())

    def test_optional_keys_keep_restored_speed_and_reasoning_collapsed(self) -> None:
        for mode in ("latency", "reasoning"):
            with self.subTest(mode=mode):
                state = FakeState(make_profiles(), LastConfig(profile_id="a" * 32, test_type=mode))
                _app, win = self.patched_window(state)
                win._handle_keys_loaded(({}, None))
                self.assertFalse(win._connection_expander.get_expanded())
                self.assertNotEqual(win._start_requirement(), KEY_REQUIRED)
                win._test_type.set_selected(0)
                self.assertTrue(win._connection_expander.get_expanded())
                win.destroy()

    def test_invalid_new_and_error_connections_remain_expanded(self) -> None:
        win = self.ready_window(key=None)
        for address in ("", "not a url"):
            with self.subTest(address=address):
                profile = replace(win._current_profile, base_url=address)
                win._load_profile_fields(profile)
                self.assertTrue(win._connection_expander.get_expanded())
                self.assertFalse(win._start_button.get_sensitive())
        win._load_profile_fields(win._current_profile)
        self.assertFalse(win._connection_expander.get_expanded())
        win._set_connection_status("Connection needs attention")
        win._sync_connection_readiness(restoring=True)
        self.assertTrue(win._connection_expander.get_expanded())
        win._set_connection_status("")
        win._key_entry.set_text("optional-key")
        self.assertTrue(win._connection_expander.get_expanded())

    def test_requirement_order_and_start_gate(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._update_controls()
            self.assertEqual(win._start_requirement(), CHECKING_KEYS)
            self.assertEqual(win._start_hint.get_text(), CHECKING_KEYS)
            self.assertFalse(win._start_button.get_sensitive())

            win._handle_keys_loaded(({}, None))
            win._fetching = True
            win._update_controls()
            self.assertEqual(win._start_requirement(), FETCHING_MODELS)
            self.assertFalse(win._start_button.get_sensitive())

            win._fetching = False
            win._queue_active = True
            win._update_controls()
            self.assertEqual(win._start_requirement(), ACTIVE_QUEUE)
            self.assertFalse(win._start_button.get_sensitive())

            win._queue_active = False
            win._base_entry.set_text("not a url")
            win._update_controls()
            self.assertEqual(win._start_requirement(), URL_ERROR)
            self.assertEqual(win._start_hint.get_text(), URL_ERROR)
            self.assertFalse(win._start_button.get_sensitive())

            win._base_entry.set_text("https://first.test/v1")
            win._update_controls()
            self.assertEqual(win._start_requirement(), FETCH_MODELS)
            self.assertFalse(win._start_button.get_sensitive())

            win._rebuild_models(["model-a"])
            win._model_checkboxes[0].set_active(True)
            win._test_type.set_selected(0)
            win._update_controls()
            self.assertEqual(win._start_requirement(), KEY_REQUIRED)

            win._key_entry.set_text("typed-key")
            with mock.patch.object(window, "detector_problem", return_value=None):
                win._update_controls()
                self.assertIsNone(win._start_requirement())
                self.assertEqual(win._start_hint.get_text(), "Selected: model-a")
                self.assertTrue(win._start_button.get_sensitive())
            win.destroy()

    def test_speed_allows_an_empty_key(self) -> None:
        win = self.ready_window(mode="latency", key=None)
        self.assertIsNone(win._start_requirement())
        self.assertTrue(win._start_button.get_sensitive())
        self.assertEqual(win._start_hint.get_text(), "Selected: model-a, model-b")
        self.assertFalse(win._forget_button.get_sensitive())

    def test_model_selection_count_and_filter_gate(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            for widget in (win._search, win._select_all_button, win._clear_models_button):
                self.assertFalse(widget.get_sensitive())
            self.assertEqual(win._models_count.get_text(), "")
            self.assertIs(win._models_list.get_row_at_index(0), win._models_placeholder)
            self.assertFalse(win._models_placeholder.get_selectable())
            self.assertFalse(win._models_placeholder.get_activatable())
            self.assertTrue(win._models_placeholder.get_visible())
            self.assertEqual(
                win._models_placeholder.get_child().get_text(),
                "No models loaded yet. Fetch models to begin.",
            )
            win._search.set_text("zzz")
            win._apply_model_filter()
            self.assertTrue(win._models_placeholder.get_visible())

            win._handle_keys_loaded(({}, None))
            win._test_type.set_selected(1)
            win._rebuild_models(["model-a", "model-b"])
            for widget in (win._search, win._select_all_button, win._clear_models_button):
                self.assertTrue(widget.get_sensitive())
            self.assertFalse(win._models_placeholder.get_visible())
            self.assertEqual(win._models_count.get_text(), "2 shown")
            win._model_checkboxes[0].set_active(True)
            self.assertEqual(win._start_hint.get_text(), "Selected: model-a")
            win._model_checkboxes[1].set_active(True)
            self.assertEqual(win._start_hint.get_text(), "Selected: model-a, model-b")
            win._model_checkboxes[0].set_active(False)
            win._model_checkboxes[1].set_active(False)
            self.assertEqual(win._start_hint.get_text(), NO_MODELS)

            win._rebuild_models([])
            for widget in (win._search, win._select_all_button, win._clear_models_button):
                self.assertFalse(widget.get_sensitive())
            self.assertTrue(win._models_placeholder.get_visible())
            self.assertEqual(
                win._models_placeholder.get_child().get_text(),
                "No models are available to select. Check the message above, then fetch again.",
            )
            self.assertEqual(win._models_count.get_text(), "0 shown")
            self.assertEqual(win._start_hint.get_text(), FETCH_MODELS)
            win.destroy()

    def test_fetch_reveals_first_model_or_fetch_button(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._handle_keys_loaded(({}, None))
            win._test_type.set_selected(1)
            with mock.patch.object(win, "_reveal_models") as reveal, mock.patch.object(
                window.GLib, "idle_add"
            ) as idle:
                win._handle_models_ok([DiscoveredModel(model) for model in ["model-a"]], win._discovery_scope())
            idle.assert_called_once_with(reveal)

            win._rebuild_models(["model-a", "model-b"])
            with mock.patch.object(win._model_checkboxes[0], "grab_focus") as focus, \
                    mock.patch.object(window.GLib, "idle_add") as idle:
                self.assertEqual(win._reveal_models(), GLib.SOURCE_REMOVE)
            focus.assert_called_once()
            idle.assert_called_once_with(win._ensure_fetched_models_visible)

            win._rebuild_models([])
            win._fetch_focus_hint = False
            with mock.patch.object(win._fetch_button, "grab_focus") as focus, \
                    mock.patch.object(window.GLib, "idle_add") as idle:
                self.assertEqual(win._reveal_models(), GLib.SOURCE_REMOVE)
            focus.assert_not_called()
            idle.assert_not_called()
            win.destroy()

    def test_first_model_map_focuses_once_and_reveals(self) -> None:
        win = self.ready_window()
        win._first_model_mapped = False
        win._fetch_focus_hint = True
        with mock.patch.object(win._model_checkboxes[0], "grab_focus") as focus, \
                mock.patch.object(win, "_watch_models_adjustment") as watch, \
                mock.patch.object(window.GLib, "idle_add") as idle:
            win._on_first_model_mapped()
            win._on_first_model_mapped()
        focus.assert_called_once()
        watch.assert_called_once()
        idle.assert_called_once_with(win._ensure_fetched_models_visible)

    def test_ensure_models_visible_aligns_the_models_section(self) -> None:
        win = self.ready_window()
        adjustment = mock.Mock()
        adjustment.get_lower.return_value = 0
        adjustment.get_value.return_value = 40
        adjustment.get_page_size.return_value = 200
        adjustment.get_upper.return_value = 600
        section = win._models_section

        def rect(y: float):
            bounds = mock.Mock()
            bounds.get_y.return_value = y
            return bounds

        def run(found: bool, y: float = 0) -> None:
            with mock.patch.object(win._setup_scroller, "get_vadjustment", return_value=adjustment), \
                    mock.patch.object(section, "compute_bounds",
                                      return_value=(found, rect(y) if found else None)):
                win._ensure_models_visible()

        run(True, 220)
        self.assertEqual(adjustment.set_value.call_args.args[0], 252)
        adjustment.set_value.reset_mock()
        adjustment.get_value.return_value = 40
        run(True, 8)
        adjustment.set_value.assert_not_called()
        adjustment.set_value.reset_mock()
        adjustment.get_value.return_value = 40
        run(True, 800)
        self.assertEqual(adjustment.set_value.call_args.args[0], 400)
        adjustment.set_value.reset_mock()
        win._watch_models_adjustment()
        run(False)
        adjustment.set_value.assert_not_called()
        self.assertTrue(win._models_adjust_handler)
        win.destroy()

    def test_fetched_first_model_remains_visible_without_forcing_section_alignment(self) -> None:
        win = self.ready_window()
        win.set_default_size(820, 600)
        win.present()
        self.pump_until(
            lambda: win.get_width() == 820 and win.get_height() == 600,
            "reduced viewport size",
        )
        win._handle_models_ok([DiscoveredModel(f"model-{index}") for index in range(8)], win._discovery_scope())

        def first_model_fits() -> bool:
            found, bounds = win._model_rows[0].compute_bounds(win._setup_scroller)
            return found and bounds.get_y() >= 0 and bounds.get_y() + bounds.get_height() <= win._setup_scroller.get_height()

        self.pump_until(first_model_fits, "first fetched model within Setup")
        self.assertFalse(win._connection_expander.get_expanded())
        self.assertTrue(win._model_rows[0].get_visible())
        self.assertNotIn(win._setup_scroller, list(self.ancestors(win._start_button)))
        win.destroy()

    def test_fetch_focus_hint_is_one_shot_and_keeps_errors(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._handle_keys_loaded(({}, None))
            win._test_type.set_selected(1)
            win._handle_models_ok([DiscoveredModel(model) for model in ["only-model"]], win._discovery_scope())
            self.assertEqual(
                win._models_status.get_text(),
                "1 model found. Focus moved to the first model; press Space to toggle it.",
            )
            self.assertTrue(win._fetch_focus_hint)
            self.assertEqual(win._checked_models(), ["only-model"])

            win._model_checkboxes[0].set_active(False)
            self.assertEqual(win._models_status.get_text(), "1 model found.")
            self.assertFalse(win._fetch_focus_hint)

            win._handle_models_ok([DiscoveredModel(model) for model in ["alpha", "beta"]], win._discovery_scope())
            self.assertEqual(
                win._models_status.get_text(),
                "2 models found. Focus moved to the first model; press Space to toggle it.",
            )
            win._search.set_text("alpha")
            self.pump_until(
                lambda: win._models_status.get_text() == "2 models found.",
                "filter change clears the fetch hint",
            )
            self.assertFalse(win._fetch_focus_hint)

            win._handle_models_error("Network down", win._discovery_scope())
            win._model_checkboxes[0].set_active(True)
            win._search.set_text("")
            win._on_search_changed(win._search)
            self.assertEqual(win._models_status.get_text(), "Network down")
            win.destroy()

    def test_delayed_stale_search_callback_does_not_clear_the_fetch_hint(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._handle_keys_loaded(({}, None))
            win._test_type.set_selected(1)
            win._handle_models_ok([DiscoveredModel(model) for model in ["alpha", "beta"]], win._discovery_scope())
            win._search.set_text("alpha")
            self.pump_until(
                lambda: win._models_count.get_text() == "1 shown",
                "initial filter application",
            )

            win._handle_models_ok([DiscoveredModel(model) for model in ["alpha", "beta"]], win._discovery_scope())
            hint = "2 models found. Focus moved to the first model; press Space to toggle it."
            self.assertEqual(win._models_status.get_text(), hint)
            win._on_search_changed(win._search)
            self.assertEqual(win._models_status.get_text(), hint)
            self.assertTrue(win._fetch_focus_hint)

            win._search.set_text("beta")
            win._on_search_changed(win._search)
            self.assertEqual(win._models_status.get_text(), "2 models found.")
            self.assertFalse(win._fetch_focus_hint)
            win.destroy()

    def test_fingerprints_require_a_key_and_report_it_next_to_the_field(self) -> None:
        win = self.ready_window(mode="fingerprints", key=None)
        self.assertEqual(win._start_requirement(), KEY_REQUIRED)
        self.assertEqual(win._start_hint.get_text(), KEY_REQUIRED)
        self.assertFalse(win._start_button.get_sensitive())
        self.assertEqual(
            win._key_status.get_text(),
            "No stored key. Required for fingerprint detection.",
        )
        focus = mock.patch.object(win._key_entry, "grab_focus")
        focused = focus.start()
        try:
            win._focus_requirement()
        finally:
            focus.stop()
        focused.assert_called_once()
        self.assertEqual(
            win._key_status.get_text(),
            "No stored key. Required for fingerprint detection.",
        )

    def test_speed_without_prompt_is_blocked(self) -> None:
        win = self.ready_window(mode="latency", prompt="")
        self.assertEqual(win._start_requirement(), NO_PROMPT)
        self.assertEqual(win._start_hint.get_text(), NO_PROMPT)
        self.assertFalse(win._start_button.get_sensitive())
        focus = mock.patch.object(win._prompt_view, "grab_focus")
        focused = focus.start()
        try:
            win._focus_requirement()
        finally:
            focus.stop()
        focused.assert_called_once()

    def test_unavailable_detector_blocks_start_with_actionable_text(self) -> None:
        win = self.ready_window(mode="fingerprints")
        problem = "Fingerprint detector is not installed. Run pnpm install in llm-model-tester."
        with mock.patch.object(window, "detector_problem", return_value=problem):
            win._update_controls()
            self.assertEqual(win._start_requirement(), problem)
            self.assertEqual(win._start_hint.get_text(), problem)
            self.assertFalse(win._start_button.get_sensitive())

    def test_url_error_focuses_base_entry_and_reports_in_connection_status(self) -> None:
        win = self.ready_window(mode="latency")
        win._base_entry.set_text("bad")
        focus = mock.patch.object(win._base_entry, "grab_focus")
        focused = focus.start()
        try:
            win._focus_requirement()
        finally:
            focus.stop()
        focused.assert_called_once()
        self.assertEqual(win._connection_status.get_text(), URL_ERROR)

    def test_no_selection_focuses_first_checkbox_and_reports_in_models_status(self) -> None:
        win = self.ready_window(mode="latency")
        for box in win._model_checkboxes:
            box.set_active(False)
        focus = mock.patch.object(win._model_checkboxes[0], "grab_focus")
        focused = focus.start()
        try:
            win._focus_requirement()
        finally:
            focus.stop()
        focused.assert_called_once()
        self.assertEqual(win._models_status.get_text(), NO_MODELS)

    def test_readiness_refreshes_on_key_url_prompt_and_model_changes(self) -> None:
        win = self.ready_window(mode="latency", key=None, prompt="")
        self.assertEqual(win._start_hint.get_text(), NO_PROMPT)

        win._prompt_view.get_buffer().set_text("Prompt")
        self.assertEqual(win._start_hint.get_text(), "Selected: model-a, model-b")

        win._base_entry.set_text("bad")
        self.assertEqual(win._start_hint.get_text(), URL_ERROR)

        win._base_entry.set_text("https://first.test/v1")
        self.assertEqual(win._start_hint.get_text(), "Selected: model-a, model-b")

        win._test_type.set_selected(0)
        self.assertEqual(win._start_hint.get_text(), KEY_REQUIRED)
        win._key_entry.set_text("typed")
        with mock.patch.object(window, "detector_problem", return_value=None):
            self.assertEqual(win._start_hint.get_text(), "Selected: model-a, model-b")

        win._model_checkboxes[0].set_active(False)
        win._model_checkboxes[1].set_active(False)
        self.assertEqual(win._start_hint.get_text(), NO_MODELS)
        win._model_checkboxes[0].set_active(True)
        self.assertEqual(win._start_hint.get_text(), "Selected: model-a")

    def test_keys_loaded_transition_updates_the_hint(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertEqual(win._start_hint.get_text(), CHECKING_KEYS)
            win._handle_keys_loaded(({}, None))
            self.assertEqual(win._start_hint.get_text(), FETCH_MODELS)
            win.destroy()

    def test_unfetched_and_empty_discovery_focus_retry_fetch(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._handle_keys_loaded(({}, None))
            self.assertFalse(win._models_fetched)
            self.assertEqual(win._start_requirement(), FETCH_MODELS)
            with mock.patch.object(win._fetch_button, "grab_focus") as focus:
                win._focus_requirement()
            focus.assert_called_once()
            win._fetching = True
            win._handle_models_ok([DiscoveredModel(model) for model in []], win._discovery_scope())
            self.assertTrue(win._models_fetched)
            self.assertEqual(win._models_status.get_text(),
                "No models returned. Check the Base URL and API key, then try Fetch models again.")
            self.assertTrue(win._fetch_button.get_sensitive())
            self.assertEqual(win._start_requirement(), FETCH_MODELS)
            with mock.patch.object(win._fetch_button, "grab_focus") as focus:
                win._focus_requirement()
            focus.assert_called_once()
            win._handle_models_ok([DiscoveredModel(model) for model in ["only-model"]], win._discovery_scope())
            self.assertEqual(
                win._models_status.get_text(),
                "1 model found. Check the connection details before starting.",
            )
            self.assertEqual(win._checked_models(), ["only-model"])

    def test_hidden_model_rows_focus_filter_instead_of_an_invisible_checkbox(self) -> None:
        win = self.ready_window()
        for checkbox in win._model_checkboxes:
            checkbox.set_active(False)
        win._search.set_text("no match")
        win._apply_model_filter()
        with mock.patch.object(win._search, "grab_focus") as focus:
            win._focus_requirement()
        focus.assert_called_once()


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ScopeAndFooterTests(UITestCase):
    def test_scope_text_formatters_cover_short_long_and_empty_selection(self) -> None:
        self.assertEqual(window._selected_scope_text([]), "No models selected.")
        self.assertEqual(window._full_scope_text([]), "No models selected.")
        self.assertEqual(window._selected_scope_text(["model-a"]), "Selected: model-a")
        self.assertEqual(
            window._selected_scope_text(["model-a", "model-b"]),
            "Selected: model-a, model-b",
        )
        five = ["m1", "m2", "m3", "m4", "m5"]
        self.assertEqual(window._selected_scope_text(five), "Selected: m1, m2 +3")
        self.assertEqual(
            window._full_scope_text(five),
            "Selected: m1, m2, m3, m4, m5",
        )
        long_names = [
            "endpoint-model-" + letter * 120 for letter in ("a", "b", "c", "d", "e")
        ]
        self.assertEqual(
            window._selected_scope_text(long_names),
            f"Selected: {long_names[0]}, {long_names[1]} +3",
        )
        self.assertEqual(
            window._full_scope_text(long_names),
            "Selected: " + ", ".join(long_names),
        )

    def test_footer_hint_is_one_line_with_full_scope_and_description(self) -> None:
        win = self.ready_window(mode="latency")
        win._rebuild_models(["m1", "m2", "m3", "m4", "m5"])
        for box in win._model_checkboxes:
            box.set_active(True)

        with self.accessible_calls() as calls:
            win._update_controls()
        full_scope = "Selected: m1, m2, m3, m4, m5"
        self.assertEqual(win._start_hint.get_text(), "Selected: m1, m2 +3")
        self.assertEqual(win._start_hint.get_tooltip_text(), full_scope)
        self.assertTrue(win._start_hint.get_wrap())
        self.assertEqual(win._start_hint.get_ellipsize(), Pango.EllipsizeMode.NONE)
        self.assertEqual(
            self.accessible_value(
                calls, win._start_button, Gtk.AccessibleProperty.DESCRIPTION
            ),
            full_scope,
        )

        win._prompt_view.get_buffer().set_text("")
        with self.accessible_calls() as calls:
            win._update_controls()
        description = self.accessible_value(
            calls, win._start_button, Gtk.AccessibleProperty.DESCRIPTION
        )
        self.assertEqual(win._start_hint.get_text(), NO_PROMPT)
        self.assertEqual(win._start_hint.get_tooltip_text(), NO_PROMPT)
        self.assertIn(full_scope, description)
        self.assertIn(NO_PROMPT, description)

    def test_shown_count_is_independent_of_selection_and_filter(self) -> None:
        win = self.ready_window(mode="latency")
        win._rebuild_models(["m1", "m2", "m3", "m4", "m5"])
        self.assertEqual(win._models_count.get_text(), "5 shown")

        win._model_checkboxes[0].set_active(True)
        win._model_checkboxes[1].set_active(True)
        self.assertEqual(win._models_count.get_text(), "5 shown")
        self.assertEqual(win._start_hint.get_text(), "Selected: m1, m2")

        win._search.set_text("m1")
        self.pump_until(
            lambda: win._models_count.get_text() == "1 shown", "filtered shown count"
        )
        self.assertEqual(win._start_hint.get_text(), "Selected: m1, m2")

        win._search.set_text("zzz")
        self.pump_until(
            lambda: win._models_count.get_text() == "0 shown", "zero-match shown count"
        )
        self.assertTrue(win._models_placeholder.get_visible())


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class BulkFilterTests(UITestCase):
    def test_bulk_actions_apply_only_to_visible_filtered_models(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._handle_keys_loaded(({}, None))
            win._test_type.set_selected(1)
            win._rebuild_models(["alpha", "beta", "alphabet", "gamma"])
            self.assertEqual(win._models_count.get_text(), "4 shown")
            self.assertEqual(win._select_all_button.get_label(), "Select all shown")
            self.assertEqual(win._clear_models_button.get_label(), "Clear shown")
            self.assertEqual(
                win._select_all_button.get_tooltip_text(),
                "Applies only to models matching the current filter.",
            )
            self.assertEqual(
                win._clear_models_button.get_tooltip_text(),
                "Applies only to models matching the current filter.",
            )

            win._model_checkboxes[1].set_active(True)
            win._search.set_text("alpha")
            self.pump_until(
                lambda: [
                    box.get_label() for box in win._visible_checkboxes()
                ]
                == ["alpha", "alphabet"],
                "visible filtered models",
            )
            self.assertEqual(
                [box.get_label() for box in win._visible_checkboxes()],
                ["alpha", "alphabet"],
            )
            self.assertEqual(win._models_count.get_text(), "2 shown")

            win._select_all_button.emit("clicked")
            self.assertEqual(win._checked_models(), ["alpha", "beta", "alphabet"])
            self.assertEqual(win._models_count.get_text(), "2 shown")
            self.assertEqual(win._start_hint.get_text(), "Selected: alpha, beta +1")

            win._clear_models_button.emit("clicked")
            self.assertEqual(win._checked_models(), ["beta"])
            self.assertEqual(win._models_count.get_text(), "2 shown")
            self.assertEqual(win._start_hint.get_text(), "Selected: beta")
            self.assertEqual(win._search.get_text(), "alpha")
            self.assertFalse(win._models_placeholder.get_visible())
            win.destroy()

    def test_zero_filter_matches_shows_hint_and_preserves_selection(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._handle_keys_loaded(({}, None))
            win._rebuild_models(["alpha", "beta"])
            win._model_checkboxes[1].set_active(True)
            win._search.set_text("zzz")
            self.pump_until(
                lambda: not win._visible_checkboxes()
                and win._models_placeholder.get_visible(),
                "no matching models",
            )

            self.assertEqual(win._visible_checkboxes(), [])
            self.assertIs(win._models_list.get_row_at_index(0), win._models_placeholder)
            self.assertFalse(win._models_placeholder.get_selectable())
            self.assertFalse(win._models_placeholder.get_activatable())
            self.assertTrue(win._models_placeholder.get_visible())
            self.assertEqual(win._models_placeholder.get_child().get_text(), NO_MATCH)
            self.assertTrue(win._models_placeholder.get_child().get_wrap())
            self.assertEqual(win._checked_models(), ["beta"])

            win._select_all_button.emit("clicked")
            win._clear_models_button.emit("clicked")
            self.assertEqual(win._checked_models(), ["beta"])
            self.assertEqual(win._search.get_text(), "zzz")

            win._search.set_text("")
            self.pump_until(
                lambda: len(win._visible_checkboxes()) == 2, "cleared model filter"
            )
            self.assertFalse(win._models_placeholder.get_visible())
            self.assertEqual(len(win._visible_checkboxes()), 2)
            win.destroy()

    def test_filter_entry_has_accessible_label(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            with self.accessible_calls() as calls:
                _app, win = self.make_window(state)
            self.assertEqual(
                self.accessible_value(
                    calls, win._search, Gtk.AccessibleProperty.LABEL
                ),
                "Filter models",
            )
            win.destroy()


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ForgetKeyTests(UITestCase):
    def test_forget_key_tracks_typed_and_stored_keys(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._handle_keys_loaded(({}, None))
            profile = win._current_profile

            self.assertFalse(win._forget_button.get_sensitive())
            win._key_entry.set_text("typed")
            self.assertTrue(win._forget_button.get_sensitive())
            win._forget_button.emit("clicked")
            self.assertEqual(win._key_entry.get_text(), "")
            self.assertFalse(win._forget_button.get_sensitive())
            self.assertEqual(win._key_status.get_text(), "No stored key. Required for fingerprint detection.")

            win._keys[profile.id] = "stored"
            win._show_key_status()
            win._update_controls()
            self.assertTrue(win._forget_button.get_sensitive())
            self.assertEqual(win._key_status.get_text(), "Key stored securely.")
            win._forget_button.emit("clicked")
            self.assertNotIn(profile.id, win._keys)
            self.assertFalse(win._forget_button.get_sensitive())
            win.destroy()

    def test_forget_key_is_disabled_while_busy(self) -> None:
        win = self.ready_window(mode="latency")
        self.assertTrue(win._forget_button.get_sensitive())
        win._queue_active = True
        win._update_controls()
        self.assertFalse(win._forget_button.get_sensitive())
        win._queue_active = False
        win._update_controls()
        self.assertTrue(win._forget_button.get_sensitive())

    def test_switching_profiles_refreshes_forget_key_state(self) -> None:
        state = FakeState(make_profiles(), LastConfig(profile_id="a" * 32))
        with self.patches(state):
            _app, win = self.make_window(state)
            win._handle_keys_loaded(({}, None))
            win._keys["a" * 32] = "first-key"
            win._show_key_status()
            win._update_controls()
            self.assertTrue(win._forget_button.get_sensitive())

            win._profile_dropdown.set_selected(1)
            self.assertEqual(win._current_profile.id, "b" * 32)
            self.assertFalse(win._forget_button.get_sensitive())

            win._profile_dropdown.set_selected(0)
            self.assertEqual(win._current_profile.id, "a" * 32)
            self.assertTrue(win._forget_button.get_sensitive())
            win.destroy()


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class EmptyStateTests(UITestCase):
    def test_empty_result_pages_offer_native_first_use_actions(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertEqual(win._stack.get_page(win._stack.get_child_by_name("results")).get_title(), "Speed")
            self.assertEqual(
                win._stack.get_page(win._stack.get_child_by_name("fingerprints")).get_title(),
                "Fingerprint",
            )

            speed_empty = win._results_content_stack.get_child_by_name("empty")
            self.assertEqual(win._results_content_stack.get_visible_child_name(), "empty")
            self.assertIsNotNone(self.find_label(speed_empty, "No speed results yet"))
            self.assertIsNotNone(
                self.find_label(
                    speed_empty,
                    "Repeat one prompt to compare how quickly models start and finish responding. "
                    "This measures responsiveness, not answer quality.",
                )
            )
            self.assertEqual(win._results_setup_button.get_label(), "Set up speed comparison")

            fp_empty = win._fp_content_stack.get_child_by_name("empty")
            self.assertEqual(win._fp_content_stack.get_visible_child_name(), "empty")
            self.assertIsNotNone(self.find_label(fp_empty, "No fingerprint results yet"))
            self.assertIsNotNone(
                self.find_label(
                    fp_empty,
                    "Compare number sequences with a fixed fingerprint library to investigate which model "
                    "an endpoint might serve.",
                )
            )
            self.assertEqual(
                win._fp_setup_button.get_label(), "Set up fingerprint detection"
            )
            win.destroy()

    def test_empty_ctas_select_workflow_and_focus_first_incomplete_input(self) -> None:
        win = self.ready_window(mode="latency", key=None, prompt="")
        key_focus = mock.patch.object(win._key_entry, "grab_focus")
        key_focused = key_focus.start()
        try:
            win._fp_setup_button.emit("clicked")
        finally:
            key_focus.stop()
        self.assertEqual(win._test_type_value(), "fingerprints")
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        key_focused.assert_called_once()

        prompt_focus = mock.patch.object(win._prompt_view, "grab_focus")
        prompt_focused = prompt_focus.start()
        try:
            win._results_setup_button.emit("clicked")
        finally:
            prompt_focus.stop()
        self.assertEqual(win._test_type_value(), "latency")
        prompt_focused.assert_called_once()

        win._prompt_view.get_buffer().set_text("Ready")
        start_focus = mock.patch.object(win._start_button, "grab_focus")
        start_focused = start_focus.start()
        try:
            win._results_setup_button.emit("clicked")
        finally:
            start_focus.stop()
        start_focused.assert_called_once()
        self.assertFalse(win._fetching)
        self.assertFalse(win._queue_active)

    def test_empty_ctas_are_disabled_and_inert_during_work_or_a_decision(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        selected_before = win._checked_models()

        win._queue_active = True
        win._update_controls()
        self.assertFalse(win._results_setup_button.get_sensitive())
        self.assertFalse(win._fp_setup_button.get_sensitive())
        win._results_setup_button.emit("clicked")
        self.assertEqual(win._test_type_value(), "latency")
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        self.assertEqual(win._checked_models(), selected_before)

        win._queue_active = False
        win._replacement_pending = True
        win._update_controls()
        self.assertFalse(win._fp_setup_button.get_sensitive())
        win._fp_setup_button.emit("clicked")
        self.assertEqual(win._test_type_value(), "latency")
        self.assertFalse(win._fetching)
        self.assertFalse(win._queue_active)
        self.assertEqual(len(win._records), 1)
        win._replacement_pending = False

    def test_content_stack_follows_rows_and_active_workflow(self) -> None:
        win = self.ready_window(mode="latency", prompt="Ready")
        win._queue_active = True
        win._rebuild_results()
        win._rebuild_fingerprints()
        self.assertEqual(win._results_content_stack.get_visible_child_name(), "waiting")
        self.assertEqual(win._stack.get_page(win._stack.get_child_by_name("results")).get_title(), "Speed")
        self.assertIsNotNone(self.find_label(
            win._results_content_stack.get_child_by_name("waiting"),
            "Waiting for the first run to finish. Completed runs and partial responses are kept if you stop."))
        win._selected_models = ["model-a"]
        win._rebuild_results()
        self.assertEqual(win._results_content_stack.get_visible_child_name(), "waiting")
        self.assertIn("model-a", win._result_rows)
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        self.assertEqual(win._results_content_stack.get_visible_child_name(), "content")
        self.assertIsNotNone(win._results_list.get_row_at_index(0))
        win._records = []
        win._selected_models = []
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "empty")

        win._test_type.set_selected(0)
        win._queue_active = True
        win._rebuild_results()
        win._rebuild_fingerprints()
        self.assertEqual(win._results_content_stack.get_visible_child_name(), "empty")
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "waiting")
        self.assertIsNotNone(self.find_label(
            win._fp_content_stack.get_child_by_name("waiting"),
            "Waiting for the first model to finish. Each round sends three prompts; completed evidence is kept if you stop."))

        win._queue_active = False
        win._detection_results = [parsed()]
        win._rebuild_fingerprints()
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "content")
        self.assertEqual(win._stack.get_page(win._stack.get_child_by_name("fingerprints")).get_title(), "Fingerprint")

        win._detection_results = []
        win._rebuild_fingerprints()
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "empty")
        self.assertEqual(win._stack.get_page(win._stack.get_child_by_name("fingerprints")).get_title(), "Fingerprint")

    def test_status_widgets_live_outside_the_empty_content_stack(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertNotIn(
                win._results_content_stack, list(self.ancestors(win._run_status))
            )
            self.assertNotIn(
                win._fp_content_stack, list(self.ancestors(win._fp_status))
            )
            self.assertTrue(win._run_status.get_visible())
            self.assertTrue(win._fp_status.get_visible())
            win.destroy()


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ReplacementTests(UITestCase):
    def test_speed_replacement_copy_and_cancel_preserve_results(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a", "model-b"]
        win._records = [
            RunRecord("model-a", 1, stream_result()),
            RunRecord("model-b", 1, stream_result()),
        ]
        win._rebuild_results()
        win._results_list.select_row(win._results_list.get_row_at_index(1))
        selected_before = win._selected_model
        tests_before = [id(record) for record in win._records]
        win._capture_snapshot("latency", "https://first.test/v1", ["model-a"], (("Prompt", "Original"),))
        snapshot_before = win._snapshots["latency"]

        dialog = self.open_replacement(win)
        self.assertIsNotNone(dialog)
        self.assertEqual(dialog.heading.get_text(), "Replace the speed results from this session?")
        self.assertEqual(
            dialog.warning.get_text(),
            "Starting another speed comparison clears these results. They cannot be recovered.",
        )
        self.assertEqual([dialog.cancel_button.get_label(), dialog.replace_button.get_label()], ["Cancel", "Replace and run"])
        self.assertIs(dialog.get_default_widget(), dialog.cancel_button)
        self.assertTrue(dialog.get_modal())
        self.assertIs(dialog.get_transient_for(), win)
        self.assertTrue(win._replacement_pending)
        self.assertFalse(win._start_button.get_sensitive())
        self.assertFalse(win._test_type.get_sensitive())
        self.assertFalse(win._base_entry.get_sensitive())
        self.assertFalse(win._forget_button.get_sensitive())
        self.assertFalse(win._stop_button.get_sensitive())

        focus = mock.patch.object(win._start_button, "grab_focus")
        focused = focus.start()
        try:
            self.answer_replacement(dialog, False)
        finally:
            focus.stop()
        self.assertFalse(win._replacement_pending)
        self.assertEqual([id(record) for record in win._records], tests_before)
        self.assertIs(win._snapshots["latency"], snapshot_before)
        self.assertEqual(win._selected_model, selected_before)
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        self.assertTrue(win._start_button.get_sensitive())
        self.assertTrue(win._test_type.get_sensitive())
        focused.assert_called_once()

    def test_fingerprint_replacement_copy(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._detection_results = [parsed()]
        dialog = self.open_replacement(win)
        self.assertIsNotNone(dialog)
        self.assertEqual(
            dialog.heading.get_text(), "Replace the fingerprint results from this session?"
        )
        self.assertEqual(
            dialog.warning.get_text(),
            "Starting another fingerprint detection clears these results. They cannot be recovered.",
        )
        self.assertEqual(dialog.replace_button.get_label(), "Replace and run")

    def test_close_and_cancel_preserve_results(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        records_before = [id(record) for record in win._records]

        dialog = self.open_replacement(win)
        dialog.close()
        self.assertFalse(win._replacement_pending)
        self.assertEqual([id(record) for record in win._records], records_before)
        self.assertTrue(win._start_button.get_sensitive())
        self.assertTrue(win._test_type.get_sensitive())

        dialog = self.open_replacement(win)
        self.answer_replacement(dialog, False)
        self.assertFalse(win._replacement_pending)
        self.assertEqual([id(record) for record in win._records], records_before)

    def test_active_queue_does_not_open_a_replacement_dialog(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        win._queue_active = True
        win._update_controls()
        win._start_button.emit("clicked")
        self.assertIsNone(win._replacement_dialog)
        self.assertEqual(len(win._records), 1)
        self.assertFalse(win._replacement_pending)
        win._queue_active = False

    def test_pending_decision_blocks_a_second_dialog_and_configuration_edits(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        dialog = self.open_replacement(win)
        self.assertIsNotNone(dialog)
        pending = win._replacement_dialog
        win._start_button.emit("clicked")
        self.assertIs(win._replacement_dialog, pending)
        self.assertTrue(win._replacement_pending)
        self.assertFalse(win._base_entry.get_sensitive())
        self.assertFalse(win._test_type.get_sensitive())
        self.assertFalse(win._start_button.get_sensitive())
        self.assertFalse(win._stop_button.get_sensitive())
        dialog.cancel_button.emit("clicked")

    def test_close_clears_pending_and_ignores_a_late_replacement_callback(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        worker = self.patch_worker(win)
        dialog = self.open_replacement(win)
        self.assertTrue(win._replacement_pending)

        win._on_close_request(win)
        self.assertFalse(win._replacement_pending)
        win._finish_replacement(dialog, True)
        self.assertFalse(win._replacement_pending)
        self.assertEqual(len(win._records), 1)
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        worker.assert_not_called()

    def test_initial_save_failure_keeps_results_and_does_not_start(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        worker = self.patch_worker(win)
        with mock.patch.object(
            window, "save_config", side_effect=OSError("disk full")
        ):
            win._start_button.emit("clicked")
        self.assertIsNone(win._replacement_dialog)
        worker.assert_not_called()
        self.assertEqual(len(win._records), 1)
        self.assertFalse(win._queue_active)
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        self.assertEqual(
            win._connection_status.get_text(),
            "Could not save settings: disk full",
        )

    def test_initial_preflight_failure_keeps_results_and_does_not_start(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        worker = self.patch_worker(win)
        win._base_entry.set_text("bad")
        win._start_button.emit("clicked")
        self.assertIsNone(win._replacement_dialog)
        worker.assert_not_called()
        self.assertEqual(len(win._records), 1)
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        self.assertEqual(win._connection_status.get_text(), URL_ERROR)
        self.assertEqual(win._start_hint.get_text(), URL_ERROR)

    def test_replacement_preflight_failure_preserves_results_and_selection(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a", "model-b"]
        win._records = [
            RunRecord("model-a", 1, stream_result()),
            RunRecord("model-b", 1, stream_result()),
        ]
        win._rebuild_results()
        win._results_list.select_row(win._results_list.get_row_at_index(1))
        selected = win._selected_model
        win._capture_snapshot("latency", "https://first.test/v1", ["model-a"], (("Prompt", "Original"),))
        snapshot_before = win._snapshots["latency"]
        worker = self.patch_worker(win)

        dialog = self.open_replacement(win)
        win._base_entry.set_text("bad")
        self.answer_replacement(dialog, True)
        self.assertEqual(len(win._records), 2)
        self.assertEqual(win._selected_model, selected)
        self.assertIs(win._snapshots["latency"], snapshot_before)
        self.assertFalse(win._queue_active)
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        self.assertEqual(win._start_hint.get_text(), URL_ERROR)
        worker.assert_not_called()

    def test_replacement_save_failure_preserves_results_and_selection(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a", "model-b"]
        win._records = [
            RunRecord("model-a", 1, stream_result()),
            RunRecord("model-b", 1, stream_result()),
        ]
        win._rebuild_results()
        win._results_list.select_row(win._results_list.get_row_at_index(1))
        selected = win._selected_model
        worker = self.patch_worker(win)

        saves = 0

        def fail_second(_config):
            nonlocal saves
            saves += 1
            if saves == 2:
                raise OSError("disk full")

        with mock.patch.object(window, "save_config", side_effect=fail_second):
            dialog = self.open_replacement(win)
            self.answer_replacement(dialog, True)
        self.assertEqual(saves, 2)
        self.assertEqual(len(win._records), 2)
        self.assertEqual(win._selected_model, selected)
        self.assertFalse(win._queue_active)
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        self.assertEqual(
            win._connection_status.get_text(),
            "Could not save settings: disk full",
        )
        worker.assert_not_called()

    def test_accepted_speed_replacement_clears_only_speed_results(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a", "model-b"]
        win._records = [
            RunRecord("model-a", 1, stream_result()),
            RunRecord("model-b", 1, stream_result()),
        ]
        win._rebuild_results()
        before_detection = [parsed()]
        win._detection_results = list(before_detection)
        win._capture_snapshot("fingerprints", "https://original.test/v1", ["old-model"], (("Rounds", 2),))
        fingerprint_snapshot = win._snapshots["fingerprints"]
        worker = self.patch_worker(win)

        dialog = self.open_replacement(win)
        self.answer_replacement(dialog, True)
        self.pump_until(lambda: worker.call_count == 1, "worker start")
        self.assertEqual(win._records, [])
        self.assertEqual(win._selected_model, "model-a")
        self.assertEqual(win._speed_interpretation.get_text(), "No runs have finished yet. 5 planned runs remain.")
        self.assertEqual(win._detection_results, before_detection)
        self.assertIs(win._snapshots["fingerprints"], fingerprint_snapshot)
        self.assertEqual(win._selected_models, ["model-a", "model-b"])
        self.assertTrue(win._queue_active)
        self.assertEqual(win._stack.get_visible_child_name(), "results")
        self.assertEqual(win._results_content_stack.get_visible_child_name(), "waiting")
        self.assertTrue(win._progress.get_visible())
        self.assertEqual(win._progress.get_fraction(), 0.0)
        self.assertEqual(
            win._waiting_states["latency"],
            {"model-a": "Waiting", "model-b": "Waiting"},
        )
        self.assertEqual(win._run_status.get_text(), "Starting speed comparison…")
        self.assertEqual(worker.call_count, 1)
        win._queue_active = False

    def test_accepted_fingerprint_replacement_clears_only_detection_results(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        detection_before = [parsed()]
        win._detection_results = list(detection_before)
        FakeFingerprintSession.instances = []
        session_patch = mock.patch.object(window, "FingerprintSession", FakeFingerprintSession)
        session_patch.start()
        self.addCleanup(session_patch.stop)

        dialog = self.open_replacement(win)
        self.answer_replacement(dialog, True)
        self.assertEqual(win._detection_results, [])
        self.assertIsNone(win._selected_detection_model)
        self.assertEqual(len(win._records), 1)
        self.assertEqual(win._selected_models, ["model-a"])
        self.assertTrue(win._queue_active)
        self.assertEqual(win._stack.get_visible_child_name(), "fingerprints")
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "waiting")
        self.assertTrue(win._fp_progress.get_visible())
        self.assertEqual(
            win._waiting_states["fingerprints"],
            {"model-a": "Waiting", "model-b": "Waiting"},
        )
        self.assertEqual(len(FakeFingerprintSession.instances), 1)
        self.assertTrue(FakeFingerprintSession.instances[0].started)
        win._queue_active = False

    def test_no_key_detection_preflight_preserves_evidence(self) -> None:
        win = self.ready_window(mode="fingerprints", key=None)
        result = parsed()
        win._detection_results = [result]
        win._rebuild_fingerprints()
        focus = mock.patch.object(win._key_entry, "grab_focus")
        focused = focus.start()
        try:
            win._begin_selected_test()
        finally:
            focus.stop()
        self.assertEqual(win._detection_results, [result])
        self.assertFalse(win._queue_active)
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        self.assertEqual(win._start_hint.get_text(), KEY_REQUIRED)
        focused.assert_called_once()

    def test_stop_stays_queue_only_while_a_decision_is_pending(self) -> None:
        win = self.ready_window(mode="latency")
        win._queue_active = False
        win._replacement_pending = True
        win._update_controls()
        self.assertFalse(win._stop_button.get_sensitive())

        win._replacement_pending = False
        win._queue_active = True
        win._update_controls()
        self.assertTrue(win._stop_button.get_sensitive())

        win._stop_event.set()
        win._update_controls()
        self.assertFalse(win._stop_button.get_sensitive())
        win._stop_event.clear()


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class InterpretationTests(UITestCase):
    def test_calibrated_detection_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed()
        text = win._detection_interpretation(result)
        self.assertIn("Evidence status: Round 1 complete", text)
        self.assertIn("1 of 2 requested rounds produced a ranking", text)
        self.assertIn("not a verified model identity", text)
        self.assertNotIn("Bank-First", text)
        self.assertNotIn("75%", text)

    def test_round_scope_is_visible_in_row_and_status(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._detection_results = [parsed()]
        win._rebuild_fingerprints()
        grid = win._fp_list.get_row_at_index(0).get_child()
        self.assertEqual(grid.get_child_at(1, 0).get_text(), "1 of 2")
        self.assertEqual(grid.get_child_at(3, 0).get_text(), "Round 1 complete")
        self.assertTrue(grid.get_child_at(3, 0).get_wrap())
        self.assertEqual(grid.get_child_at(3, 0).get_ellipsize(), Pango.EllipsizeMode.NONE)
        header = win._fp_content_stack.get_child_by_name("content")
        self.assertIsNotNone(self.find_label(header, "Rounds scored"))

    def test_single_requested_round_omits_the_scored_fraction(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed(requested_rounds=1)
        self.assertEqual(result.evidence_status, "Complete ranking")
        self.assertEqual(win._evidence_label(result), "Round 1 complete")
        interpretation = win._detection_interpretation(result)
        self.assertNotIn("Bank-First", interpretation)
        self.assertIn("Evidence status: Round 1 complete.", interpretation)
        self.assertNotIn("1 of 1 requested rounds", interpretation)

    def test_responses_detection_failure_offers_protocol_switch(self) -> None:
        win = self.ready_window(mode="fingerprints")
        round_ = scored_round()
        round_["samples"][0]["error"] = "HTTP 404"
        result = parsed([round_])
        hint = ("If this endpoint does not support Responses, change Protocol to "
                "Chat Completions in Setup, then run current setup.")
        win._capture_snapshot(
            "fingerprints", "https://first.test/v1", ["model-a"], (("Protocol", "Responses"),)
        )
        self.assertIn(hint, win._detection_interpretation(result))
        win._capture_snapshot(
            "fingerprints", "https://first.test/v1", ["model-a"], (("Protocol", "Chat Completions"),)
        )
        self.assertNotIn(hint, win._detection_interpretation(result))

    def test_partial_detection_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        round_ = scored_round(label="Partial sample ranking")
        round_["analysis"]["used_outputs"] = 1
        result = parsed([round_])
        self.assertEqual(result.evidence_status, "Partial ranking")
        text = win._detection_interpretation(result)
        self.assertIn("Only 1 of 3 samples was valid", text)
        self.assertIn("probability is unavailable because the evidence is incomplete", text)
        self.assertIn("Review sample errors", text)
        self.assertIn("1 of 2 requested rounds produced a ranking", text)
        round_["analysis"]["used_outputs"] = 2
        self.assertIn("2 of 3 samples were valid", win._detection_interpretation(parsed([round_])))

    def test_not_a_model_reply_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([scored_round(label="Not like a language model reply")])
        text = win._detection_interpretation(result)
        self.assertIn("Evidence status: No identified reply", text)
        self.assertIn("Do not treat its candidate ranking as identity evidence", text)
        self.assertIn("1 of 2 requested rounds produced a ranking", text)

    def test_uncalibrated_interpretation_never_claims_confidence(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([scored_round(label="Uncalibrated ranking")])
        text = win._detection_interpretation(result)
        self.assertIn("Evidence status: Uncalibrated ranking", text)
        self.assertIn("A probability is unavailable", text)
        self.assertIn("not a complete probability ranking", text)
        self.assertIn("1 of 2 requested rounds produced a ranking", text)
        self.assertNotIn("calibrated probability", text)

    def test_not_scored_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([])
        self.assertEqual(result.evidence_status, "No ranking")
        self.assertIn("Evidence status: No ranking. No round produced a candidate ranking.",
                      win._detection_interpretation(result))

    def test_later_unscored_round_is_reported_without_losing_retained_evidence(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([scored_round(1), no_score_round(2)])
        self.assertEqual(result.evidence_status, "Complete ranking")
        self.assertEqual(result.calibrated_probability, 0.75)
        text = win._detection_interpretation(result)
        self.assertNotIn("Probability within the fingerprint library", text)
        self.assertIn("Evidence status: Round 1 complete", text)
        self.assertIn(
            "1 of 2 requested rounds produced a ranking; this evidence comes from round 1.",
            text,
        )
        self.assertNotIn("A later round did not produce a ranking", text)

    def test_cancelled_and_failed_evidence_is_appended(self) -> None:
        win = self.ready_window(mode="fingerprints")
        cancelled = parsed(cancelled=True)
        text = win._detection_interpretation(cancelled)
        self.assertIn("Detection was stopped; completed evidence is retained.", text)
        self.assertNotIn("calibrated probability", win._detection_interpretation(parsed([], cancelled=True)))

        failed = parsed([no_score_round(1, "connection reset")])
        failed_text = win._detection_interpretation(failed)
        self.assertEqual(failed.evidence_status, "No ranking")
        self.assertIn("Evidence status: No ranking. No round produced a candidate ranking.", failed_text)
        self.assertIn("Some detection work failed. Check the connection, key and timeout", failed_text)
        self.assertEqual(failed_text.lower().count("review the errors below"), 1)
        self.assertNotIn("calibrated probability", failed_text)

    def test_failed_no_score_keeps_status_outside_the_empty_stack(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._queue_active = True
        win._rebuild_fingerprints()
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "waiting")
        win._handle_detection_progress(
            DetectionProgress("queue_done", reason="error", message="boom", completed=0, total=1)
        )
        self.assertEqual(
            win._fp_status.get_text(),
            "Detection failed: boom. Check the connection, key and timeout; completed evidence is retained below.",
        )
        self.assertTrue(win._fp_status.get_visible())
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "empty")
        self.assertFalse(win._fp_progress.get_visible())
        self.assertNotIn(
            win._fp_content_stack, list(self.ancestors(win._fp_status))
        )

    def test_detection_percentage_only_on_calibrated_rounds(self) -> None:
        win = self.ready_window(mode="fingerprints")
        calibrated = self.render_detection(win, parsed())
        self.assertIn("score 0.100", calibrated)
        self.assertIn("raw probability 75.0%", calibrated)
        self.assertIn("raw probability 25.0%", calibrated)
        self.assertIn("75%", win._fp_finding_probability.get_text())
        self.assertNotIn("score 0.100", win._fp_interpretation.get_text())

        uncalibrated = self.render_detection(
            win, parsed([scored_round(label="Uncalibrated ranking")])
        )
        self.assertIn("score 0.100", uncalibrated)
        self.assertIn("raw probability 75.0%", uncalibrated)
        self.assertNotIn("%", win._fp_interpretation.get_text())

        round_ = scored_round(label="Partial sample ranking")
        round_["analysis"]["used_outputs"] = 1
        partial = self.render_detection(win, parsed([round_]))
        self.assertIn("score 0.100", partial)
        self.assertIn("raw probability 75.0%", partial)
        self.assertNotIn("%", win._fp_interpretation.get_text())

    def test_detection_interpretation_is_shown_once_above_raw_detail(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed()
        detail = self.render_detection(win, result)
        interpretation = win._detection_interpretation(result)
        self.assertEqual(win._fp_interpretation.get_text(), interpretation)
        self.assertIn("Bank-First", detail)
        self.assertNotIn(interpretation, detail)

    def test_failures_remain_visible_outside_collapsed_technical_details(self) -> None:
        win = self.ready_window(mode="fingerprints")
        round_ = scored_round()
        round_["samples"][0]["error"] = "response timed out"
        result = parsed([round_, no_score_round(2, "connection reset")], cancelled=True)
        detail = self.render_detection(win, result)
        self.assertFalse(win._fp_technical.get_expanded())
        self.assertIn("Fingerprint library:", detail)
        self.assertIn("Bank-First", detail)
        self.assertIn("sample 1: response timed out", win._fp_failures.get_text())
        self.assertIn("Round 2: connection reset", win._fp_failures.get_text())
        self.assertIn("stopped", win._fp_failures.get_text())
        self.assertTrue(win._fp_failures.get_visible())
        self.assertNotIn(win._fp_technical, self.ancestors(win._fp_failures))
        self.assertNotIn(win._fp_technical, self.ancestors(win._fp_interpretation))

    def test_empty_failure_area_is_hidden(self) -> None:
        win = self.ready_window(mode="fingerprints")
        self.render_detection(win, parsed())
        self.assertEqual(win._fp_failures.get_text(), "")
        self.assertFalse(win._fp_failures.get_visible())

    def test_probability_boundaries_and_malformed_values_stay_separate_from_evidence(self) -> None:
        win = self.ready_window(mode="fingerprints")
        for probability, status, displayed in (
            (0.0, "Round 1 complete", "0%"),
            (1.0, "Round 1 complete", "100%"),
            (None, "Uncalibrated ranking", window.DASH),
            ("invalid", "Uncalibrated ranking", window.DASH),
        ):
            with self.subTest(probability=probability):
                round_ = scored_round()
                round_["analysis"]["results"][0]["probability"] = probability
                result = parsed([round_])
                self.render_detection(win, result)
                grid = win._fp_list.get_row_at_index(0).get_child()
                self.assertEqual(grid.get_child_at(3, 0).get_text(), status)
                self.assertEqual(grid.get_child_at(4, 0).get_text(), displayed)
                if displayed == window.DASH:
                    self.assertIn("Unavailable", grid.get_child_at(4, 0).get_tooltip_text())
                else:
                    self.assertIn(f"Probability within the fingerprint library: {displayed}",
                                  win._fp_finding_probability.get_text())

    def test_speed_interpretations_cover_zero_attempts_failures_and_success(self) -> None:
        win = self.ready_window(mode="latency")
        win._speed_runs = 1
        win._selected_models = ["model-a"]
        win._records = []
        win._rebuild_results()
        win._render_detail("model-a")
        self.assertEqual(
            win._speed_interpretation.get_text(),
            "No runs have finished yet. 1 planned runs remain.",
        )

        win._records = [
            RunRecord("model-a", 1, stream_result(status="error", error="HTTP 500", http_status=500))
        ]
        win._rebuild_results()
        win._render_detail("model-a")
        self.assertEqual(
            win._speed_interpretation.get_text(),
            "None of 1 attempted run succeeded out of 1 planned runs. Review the errors below before comparing timings.",
        )

        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        win._render_detail("model-a")
        interpretation = win._speed_interpretation.get_text()
        self.assertEqual(
            interpretation,
            "1 successful of 1 attempted and 1 planned runs. Median time to first text: 100.0 ms; "
            "median total duration: 0.500 s. Speed does not measure answer quality.",
        )
        self.assertNotIn(interpretation, win._detail_label.get_text())
        self.assertIn("Model: model-a", win._detail_label.get_text())

    def test_responses_speed_failure_offers_protocol_switch_and_summary_names_it(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [
            RunRecord(
                "model-a",
                1,
                stream_result(status="error", error="HTTP 404", http_status=404),
            )
        ]
        win._rebuild_results()
        hint = ("If this endpoint does not support Responses, change Protocol to "
                "Chat Completions in Setup, then run current setup.")
        win._capture_snapshot(
            "latency", "https://first.test/v1", ["model-a"], (("Protocol", "Responses"),)
        )
        win._render_detail("model-a")
        self.assertIn(hint, win._speed_interpretation.get_text())
        self.assertIn("Responses", win._provenance["latency"][0].get_text())

        win._capture_snapshot(
            "latency", "https://first.test/v1", ["model-a"], (("Protocol", "Chat Completions"),)
        )
        win._render_detail("model-a")
        self.assertNotIn(hint, win._speed_interpretation.get_text())
        self.assertIn("Chat Completions", win._provenance["latency"][0].get_text())

    def test_selection_clearing_clears_both_interpretations(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        win._render_detail("model-a")
        self.assertTrue(win._speed_interpretation.get_text())
        win._on_result_selected(win._results_list, None)
        self.assertEqual(win._speed_interpretation.get_text(), "")

        win._detection_results = [parsed()]
        win._rebuild_fingerprints()
        win._on_detection_selected(win._fp_list, win._fp_list.get_row_at_index(0))
        self.assertTrue(win._fp_interpretation.get_text())
        win._on_detection_selected(win._fp_list, None)
        self.assertEqual(win._fp_interpretation.get_text(), "")


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ProgressAndStatusTests(UITestCase):
    def test_speed_progress_advances_only_on_completed_runs(self) -> None:
        win = self.ready_window(mode="latency")
        win._queue_active = True
        win._progress.set_fraction(0.0)
        self.assertFalse(win._progress.get_show_text())
        win._handle_progress(
            Progress("run_started", model="model-a", run_index=1, completed=0, total=4)
        )
        self.assertEqual(win._progress.get_fraction(), 0.0)
        self.assertEqual(win._progress.get_text(), "0 of 4 runs")
        self.assertEqual(win._progress_count.get_text(), "0 of 4 runs")
        self.assertEqual(
            win._run_status.get_text(),
            "model-a · run 1 · 0 of 4 runs finished. Waiting for the response…",
        )

        record = RunRecord("model-a", 1, stream_result())
        win._handle_progress(
            Progress(
                "run_finished",
                model="model-a",
                run_index=1,
                completed=1,
                total=4,
                record=record,
            )
        )
        self.assertEqual(win._progress.get_fraction(), 0.25)
        self.assertEqual(win._progress.get_text(), "1 of 4 runs")
        self.assertEqual(win._progress_count.get_text(), "1 of 4 runs")
        win._progress.set_visible(True)
        self.assertTrue(win._progress_count.get_visible())
        win._progress.set_visible(False)
        self.assertFalse(win._progress_count.get_visible())

    def test_speed_terminal_statuses_and_failure(self) -> None:
        win = self.ready_window(mode="latency")
        win._queue_active = True
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._handle_progress(
            Progress("queue_done", completed=1, total=1, reason="completed")
        )
        self.assertEqual(
            win._run_status.get_text(),
            "Finished: 1 of 1 run succeeded. Select a model to review its results.",
        )
        self.assertFalse(win._progress.get_visible())
        self.assertFalse(win._queue_active)

        win._queue_active = True
        win._handle_progress(Progress("queue_done", completed=1, total=2, reason="stopped"))
        self.assertEqual(
            win._run_status.get_text(),
            "Stopped. Completed runs and partial responses are kept below.",
        )
        self.assertEqual(len(win._records), 1)

        win._queue_active = True
        win._connection_expander.set_expanded(False)
        win._handle_progress(Progress("queue_done", completed=1, total=2, reason="auth"))
        self.assertEqual(win._run_status.get_text(), AUTH_TEXT)
        self.assertEqual(len(win._records), 1)
        self.assertTrue(win._connection_expander.get_expanded())

        win._queue_active = True
        win._handle_queue_error("boom")
        self.assertEqual(
            win._run_status.get_text(),
            "Speed comparison failed: boom. Check the connection and try again; any completed results are kept below.",
        )
        self.assertEqual(len(win._records), 1)
        self.assertFalse(win._progress.get_visible())

    def test_detection_terminal_statuses_and_evidence_retention(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed()
        win._detection_results = [result]
        win._queue_active = True
        win._handle_detection_progress(
            DetectionProgress("queue_done", reason="stopped", completed=0, total=1)
        )
        self.assertEqual(
            win._fp_status.get_text(),
            "Stopped. Completed evidence is retained below.",
        )
        self.assertEqual(win._detection_results, [result])
        self.assertFalse(win._fp_progress.get_visible())

        win._queue_active = True
        win._connection_expander.set_expanded(False)
        win._handle_detection_progress(
            DetectionProgress("queue_done", reason="auth", completed=0, total=1)
        )
        self.assertEqual(win._fp_status.get_text(), AUTH_TEXT)
        self.assertTrue(win._connection_expander.get_expanded())

        win._queue_active = True
        win._handle_detection_progress(
            DetectionProgress("queue_done", reason="completed", completed=2, total=2)
        )
        self.assertEqual(win._fp_status.get_text(), "Finished: 2 models.")

    def test_detection_waiting_reports_queue_count_and_determinate_progress(self) -> None:
        win = self.ready_window(mode="fingerprints")
        with mock.patch.object(window, "FingerprintSession", FakeFingerprintSession):
            win._start_detection("https://first.test/v1", win._checked_models())
        win._detection_started = time.monotonic()
        win._detection_total = 2
        win._detection_completed = 0
        win._detection_target = ""
        win._detection_activity = ""
        win._set_detection_status()
        self.assertTrue(win._fp_status.get_text().startswith("0 of 2 models finished"))
        self.assertFalse(win._fp_progress.get_show_text())
        self.assertEqual(win._fp_progress.get_text(), "0 of 2 models")
        self.assertEqual(win._fp_progress_count.get_text(), "0 of 2 models")
        self.assertTrue(win._fp_progress_count.get_visible())

        win._handle_detection_progress(
            DetectionProgress(
                "model_started", model="selected-model", rounds=1, completed=0, total=2
            )
        )
        self.assertEqual(win._fp_progress.get_fraction(), 0.0)
        self.assertEqual(win._fp_progress.get_text(), "0 of 2 models")
        self.assertIn("0 of 2 models finished · selected-model", win._fp_status.get_text())

        win._handle_detection_progress(
            DetectionProgress(
                "model_finished",
                model="selected-model",
                completed=1,
                total=2,
                result=parsed(),
            )
        )
        self.assertEqual(win._fp_progress.get_fraction(), 0.5)
        self.assertEqual(win._fp_progress.get_text(), "1 of 2 models")
        self.assertTrue(win._fp_status.get_text().startswith("1 of 2 models finished"))

        win._handle_detection_progress(
            DetectionProgress(
                "model_progress",
                model="selected-model",
                completed=0,
                total=2,
                message="round 2 of 3",
            )
        )
        self.assertEqual(win._fp_progress.get_fraction(), 0.5)
        self.assertEqual(win._fp_progress.get_text(), "1 of 2 models")

        win._fingerprint_session = mock.Mock()
        with mock.patch.object(win._fp_progress, "pulse") as pulse:
            win._detection_tick()
        pulse.assert_not_called()
        win._fingerprint_session = None

    def test_detection_queue_reports_waiting_running_finished_and_stopped_states(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._queue_active = True
        win._reset_waiting_queue("fingerprints", ["model-a", "model-b"])
        queue = win._waiting_queues["fingerprints"]
        scroll = win._waiting_scrolls["fingerprints"]
        states = win._waiting_states["fingerprints"]
        disclosure = win._queue_disclosures["fingerprints"]
        win._fp_progress.set_visible(True)
        self.assertTrue(scroll.get_visible())
        self.assertTrue(disclosure.get_expanded())
        self.assertTrue(disclosure.get_visible())
        self.assertIs(disclosure.get_child(), scroll)
        self.assertIs(disclosure.get_parent(), win._fp_waiting)
        self.assertIs(win._waiting_rows["fingerprints"]["model-a"], queue.get_row_at_index(0))
        self.assertEqual([states["model-a"], states["model-b"]], ["Waiting", "Waiting"])
        row = win._waiting_rows["fingerprints"]["model-a"]
        self.assertEqual(row.get_child().get_first_child().get_text(), "model-a")
        row_state = row.get_child().get_last_child()
        self.assertEqual(row_state.get_text(), "Waiting")

        win._handle_detection_progress(
            DetectionProgress(
                "model_started", model="model-a", rounds=2, completed=0, total=2
            )
        )
        self.assertEqual(states["model-a"], "Running · detecting 2 rounds")
        self.assertEqual(win._fp_progress.get_text(), "0 of 2 models")

        win._handle_detection_progress(
            DetectionProgress(
                "model_progress",
                model="model-a",
                message="round 1 of 2",
                completed=0,
                total=2,
            )
        )
        self.assertEqual(states["model-a"], "Running · round 1 of 2")
        self.assertEqual(win._fp_progress.get_fraction(), 0.0)

        win._handle_detection_progress(
            DetectionProgress(
                "model_finished",
                model="model-a",
                completed=1,
                total=2,
                result=replace(parsed(), model="model-a"),
            )
        )
        self.assertEqual(states["model-a"], "Finished · 1/2 rounds produced a ranking.")
        self.assertEqual(win._fp_progress.get_text(), "1 of 2 models")
        self.assertEqual(
            win._fp_content_stack.get_visible_child_name(), "content"
        )
        self.assertIs(disclosure.get_child(), scroll)
        self.assertIs(disclosure.get_parent(), win._result_contents["fingerprints"])
        self.assertIs(
            win._result_contents["fingerprints"].get_first_child(), disclosure
        )
        self.assertTrue(disclosure.get_visible())

        win._handle_detection_progress(
            DetectionProgress(
                "model_started", model="model-b", rounds=2, completed=1, total=2
            )
        )
        self.assertEqual(states["model-b"], "Running · detecting 2 rounds")
        with self.accessible_calls() as calls:
            win._handle_detection_progress(
                DetectionProgress("queue_done", reason="stopped", completed=1, total=2)
            )
        self.assertEqual(states["model-a"], "Finished · 1/2 rounds produced a ranking.")
        self.assertEqual(states["model-b"], "Stopped · No result returned; see status above.")
        self.assertFalse(win._fp_progress.get_visible())
        self.assertFalse(win._queue_active)
        self.assertIs(disclosure.get_child(), scroll)
        self.assertIs(disclosure.get_parent(), win._result_contents["fingerprints"])
        self.assertIs(win._result_contents["fingerprints"].get_first_child(), disclosure)
        self.assertFalse(disclosure.get_expanded())
        summary = "Queue history — Finished: 1 · Stopped: 1"
        self.assertEqual(disclosure.get_label_widget().get_text(), summary)
        self.assertEqual(
            self.accessible_value(calls, disclosure, Gtk.AccessibleProperty.LABEL),
            summary,
        )

    def test_detection_finished_queue_retains_the_evidence_count_with_the_error(self) -> None:
        win = self.ready_window(mode="fingerprints")
        disclosure = win._queue_disclosures["fingerprints"]
        win._queue_active = True
        win._reset_waiting_queue("fingerprints", ["model-a"])
        win._handle_detection_progress(
            DetectionProgress(
                "model_finished",
                model="model-a",
                completed=1,
                total=1,
                result=replace(parsed([]), model="model-a", error="connection reset"),
            )
        )
        self.assertEqual(
            win._waiting_states["fingerprints"]["model-a"],
            "Finished with errors · 0/2 rounds produced a ranking. connection reset",
        )
        with self.accessible_calls() as calls:
            win._handle_detection_progress(
                DetectionProgress("queue_done", reason="error", completed=1, total=1)
            )
        summary = "Queue history — Finished with errors: 1"
        self.assertEqual(disclosure.get_label_widget().get_text(), summary)
        self.assertEqual(
            self.accessible_value(calls, disclosure, Gtk.AccessibleProperty.LABEL),
            summary,
        )

        win._detection_results = []
        win._reset_waiting_queue("fingerprints", ["model-a"])
        win._queue_active = True
        win._handle_detection_progress(
            DetectionProgress(
                "model_finished",
                model="model-a",
                completed=1,
                total=1,
                result=replace(
                    parsed([], cancelled=True),
                    model="model-a",
                    error="cancelled by user",
                ),
            )
        )
        self.assertEqual(
            win._waiting_states["fingerprints"]["model-a"],
            "Stopped · 0/2 rounds produced a ranking. Detection stopped; completed rounds are retained.",
        )
        win._handle_detection_progress(
            DetectionProgress("queue_done", reason="stopped", completed=1, total=1)
        )
        self.assertEqual(
            disclosure.get_label_widget().get_text(),
            "Queue history — Stopped: 1",
        )

        failed_round = scored_round(index=2)
        failed_round["samples"][0]["error"] = "response timed out"
        win._detection_results = []
        win._reset_waiting_queue("fingerprints", ["model-a"])
        win._queue_active = True
        win._handle_detection_progress(
            DetectionProgress(
                "model_finished",
                model="model-a",
                completed=1,
                total=1,
                result=replace(
                    parsed([failed_round], cancelled=True),
                    model="model-a",
                    error="cancelled by user",
                ),
            )
        )
        with self.accessible_calls() as calls:
            win._handle_detection_progress(
                DetectionProgress("queue_done", reason="stopped", completed=1, total=1)
            )
        summary = "Queue history — Stopped: 1 (1 with errors)"
        self.assertEqual(disclosure.get_label_widget().get_text(), summary)
        self.assertEqual(
            self.accessible_value(calls, disclosure, Gtk.AccessibleProperty.LABEL),
            summary,
        )

    def test_detection_stop_before_any_result_replaces_the_waiting_copy(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._queue_active = True
        win._reset_waiting_queue("fingerprints", ["model-a", "model-b"])
        disclosure = win._queue_disclosures["fingerprints"]
        self.assertTrue(disclosure.get_expanded())
        self.assertTrue(disclosure.get_visible())
        win._handle_detection_progress(
            DetectionProgress(
                "model_started", model="model-a", rounds=1, completed=0, total=2
            )
        )
        win._fp_progress.set_visible(True)
        win._handle_detection_progress(
            DetectionProgress("queue_done", reason="stopped", completed=0, total=2)
        )
        self.assertFalse(win._fp_progress.get_visible())
        states = win._waiting_states["fingerprints"]
        self.assertEqual(states["model-a"], "Stopped · No result returned; see status above.")
        self.assertEqual(states["model-b"], "Not run")
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "waiting")
        waiting = win._fp_content_stack.get_child_by_name("waiting")
        self.assertIsNotNone(self.find_label(waiting, "No results finished"))
        self.assertIsNone(self.find_label(waiting, "Waiting for the first result"))
        self.assertIsNotNone(
            self.find_label(
                waiting,
                "Open Queue history to review each model, or return to Setup to try again.",
            )
        )
        self.assertFalse(disclosure.get_expanded())
        self.assertTrue(disclosure.get_visible())
        self.assertTrue(win._waiting_scrolls["fingerprints"].get_visible())

        win._reset_waiting_queue("fingerprints", ["model-c"])
        win._queue_active = True
        win._handle_detection_progress(
            DetectionProgress(
                "model_started", model="model-c", rounds=1, completed=0, total=1
            )
        )
        win._handle_detection_progress(
            DetectionProgress("queue_done", reason="auth", completed=0, total=1)
        )
        self.assertEqual(
            win._waiting_states["fingerprints"]["model-c"],
            "Finished with errors · No result returned; see status above.",
        )
        self.assertEqual(win._fp_status.get_text(), AUTH_TEXT)

    def test_speed_queue_tracks_runs_and_retains_the_completed_final_detail(self) -> None:
        win = self.ready_window(mode="latency", prompt="Ready")
        win._speed_runs = 2
        win._selected_models = ["model-a", "model-b"]
        win._queue_active = True
        win._reset_waiting_queue("latency", ["model-a", "model-b"])
        scroll = win._waiting_scrolls["latency"]
        disclosure = win._queue_disclosures["latency"]
        win._progress.set_visible(True)
        win._rebuild_results()
        self.assertEqual(win._results_content_stack.get_visible_child_name(), "waiting")
        self.assertTrue(scroll.get_visible())
        self.assertIs(disclosure.get_child(), scroll)
        self.assertIs(disclosure.get_parent(), win._results_waiting)

        win._handle_progress(
            Progress("run_started", model="model-a", run_index=1, completed=0, total=4)
        )
        self.assertEqual(
            win._waiting_states["latency"]["model-a"], "Running run 1 of 2"
        )
        self.assertEqual(win._progress.get_text(), "0 of 4 runs")

        win._handle_progress(
            Progress(
                "run_finished",
                model="model-a",
                run_index=1,
                completed=1,
                total=4,
                record=RunRecord("model-a", 1, stream_result()),
            )
        )
        self.assertEqual(
            win._waiting_states["latency"]["model-a"], "Finished run 1 of 2"
        )
        self.assertEqual(win._progress.get_fraction(), 0.25)
        self.assertEqual(win._progress.get_text(), "1 of 4 runs")
        self.assertEqual(win._results_content_stack.get_visible_child_name(), "content")
        self.assertIs(disclosure.get_child(), scroll)
        self.assertIs(disclosure.get_parent(), win._result_contents["latency"])
        self.assertIs(win._result_contents["latency"].get_first_child(), disclosure)

        win._handle_progress(
            Progress("run_started", model="model-a", run_index=2, completed=1, total=4)
        )
        self.assertEqual(
            win._waiting_states["latency"]["model-a"], "Running run 2 of 2"
        )
        self.assertEqual(win._progress.get_fraction(), 0.25)
        self.assertEqual(win._progress.get_text(), "1 of 4 runs")
        win._handle_progress(
            Progress(
                "run_finished",
                model="model-a",
                run_index=2,
                completed=2,
                total=4,
                record=RunRecord("model-a", 2, stream_result()),
            )
        )
        with self.accessible_calls() as calls:
            win._handle_progress(
                Progress("queue_done", reason="stopped", completed=2, total=4)
            )
        self.assertEqual(
            win._waiting_states["latency"]["model-a"], "Finished · Finished run 2 of 2."
        )
        self.assertEqual(win._waiting_states["latency"]["model-b"], "Not run")
        self.assertFalse(win._progress.get_visible())
        self.assertIs(disclosure.get_child(), scroll)
        self.assertIs(disclosure.get_parent(), win._result_contents["latency"])
        self.assertFalse(disclosure.get_expanded())
        summary = "Queue history — Finished: 1 · Not run: 1"
        self.assertEqual(disclosure.get_label_widget().get_text(), summary)
        self.assertEqual(
            self.accessible_value(calls, disclosure, Gtk.AccessibleProperty.LABEL),
            summary,
        )

    def test_speed_queue_distinguishes_partial_running_and_unrun_models(self) -> None:
        win = self.ready_window(mode="latency", prompt="Ready")
        win._speed_runs = 3
        win._selected_models = ["model-a", "model-b", "model-c"]
        win._queue_active = True
        win._reset_waiting_queue("latency", ["model-a", "model-b", "model-c"])
        win._rebuild_results()
        win._handle_progress(
            Progress("run_started", model="model-a", run_index=1, completed=0, total=9)
        )
        win._handle_progress(
            Progress(
                "run_finished",
                model="model-a",
                run_index=1,
                completed=1,
                total=9,
                record=RunRecord("model-a", 1, stream_result()),
            )
        )
        win._handle_progress(
            Progress("run_started", model="model-b", run_index=1, completed=1, total=9)
        )
        win._handle_progress(
            Progress("queue_done", reason="stopped", completed=1, total=9)
        )
        states = win._waiting_states["latency"]
        self.assertEqual(states["model-a"], "Stopped · Finished run 1 of 3.")
        self.assertEqual(states["model-b"], "Stopped · No result returned; see status above.")
        self.assertEqual(states["model-c"], "Not run")
        self.assertEqual(
            win._queue_disclosures["latency"].get_label_widget().get_text(),
            "Queue history — Stopped: 2 · Not run: 1",
        )

    def test_starting_a_mode_resets_only_its_queue(self) -> None:
        win = self.ready_window()
        win._reset_waiting_queue("fingerprints", ["old-a", "old-b"])
        win._reset_waiting_queue("latency", ["old-a"])
        latency_disclosure = win._queue_disclosures["latency"]
        with self.accessible_calls() as calls:
            win._reset_waiting_queue("fingerprints", ["new-a"])
        disclosure = win._queue_disclosures["fingerprints"]
        self.assertTrue(disclosure.get_expanded())
        self.assertTrue(disclosure.get_visible())
        self.assertTrue(latency_disclosure.get_expanded())
        self.assertTrue(latency_disclosure.get_visible())
        self.assertEqual(
            list(win._waiting_states["fingerprints"]), ["new-a"]
        )
        self.assertEqual(win._waiting_states["fingerprints"]["new-a"], "Waiting")
        self.assertIsNone(win._waiting_queues["fingerprints"].get_row_at_index(1))
        self.assertEqual(list(win._waiting_states["latency"]), ["old-a"])
        self.assertEqual(
            self.accessible_value(
                calls,
                win._waiting_rows["fingerprints"]["new-a"],
                Gtk.AccessibleProperty.LABEL,
            ),
            "new-a: Waiting",
        )

    def test_terminal_queue_summary_counts_each_outcome_once(self) -> None:
        win = self.ready_window(mode="latency", prompt="Ready")
        win._speed_runs = 1
        win._selected_models = ["model-a", "model-b", "model-c", "model-d"]
        win._queue_active = True
        win._reset_waiting_queue("latency", ["model-a", "model-b", "model-c", "model-d"])
        win._records = [
            RunRecord("model-a", 1, stream_result()),
            RunRecord("model-b", 1, stream_result(status="error", error="HTTP 500", http_status=500)),
        ]
        for model in ("model-a", "model-b", "model-c"):
            win._update_waiting_model("latency", model, "Running run 1 of 1")
        win._finish_waiting_queue("latency", "stopped")
        states = win._waiting_states["latency"]
        self.assertEqual(states["model-a"], "Finished · Finished run 1 of 1.")
        self.assertEqual(
            states["model-b"], "Finished with errors · Finished run 1 of 1. 1 run failed."
        )
        self.assertEqual(states["model-c"], "Stopped · No result returned; see status above.")
        self.assertEqual(states["model-d"], "Not run")
        self.assertEqual(
            win._queue_disclosures["latency"].get_label_widget().get_text(),
            "Queue history — Finished: 1 · Finished with errors: 1 · Stopped: 1 · Not run: 1",
        )

    def test_terminal_outcomes_are_announced(self) -> None:
        if not hasattr(Gtk.Window, "announce"):
            self.skipTest("GTK announce is unavailable")
        win = self.ready_window(mode="latency")
        win._queue_active = True
        with mock.patch.object(win, "announce") as announce:
            win._handle_progress(
                Progress("queue_done", completed=0, total=1, reason="completed")
            )
        announce.assert_called_with(
            "Finished: 0 of 0 runs succeeded. Select a model to review its results.",
            Gtk.AccessibleAnnouncementPriority.MEDIUM,
        )


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class LayoutAndAccessibilityTests(UITestCase):
    def test_setup_footer_and_task_chooser_layout(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertEqual(win.get_default_size(), (1000, 760))
            page = self.scroll_child(win._setup_scroller)
            first = page.get_first_child()
            self.assertIs(first, win._test_type.get_parent())
            self.assertIs(first.get_next_sibling(), win._mode_hint)
            sections = []
            child = page.get_first_child()
            while child is not None:
                sections.append(child)
                child = child.get_next_sibling()
            self.assertIs(win._profile_dropdown.get_parent(), first)
            self.assertIsNotNone(self.find_label(first, "Profile"))
            self.assertIsNotNone(self.find_label(sections[2], "Connection"))
            self.assertIsNotNone(self.find_label(sections[3], "Models"))
            self.assertIsNotNone(self.find_label(sections[4], "Test settings"))
            self.assertFalse(win._test_stack.get_vhomogeneous())
            self.assertEqual([win._stack.get_pages().get_item(index).get_name() for index in range(4)],
                             ["setup", "fingerprints", "results", "reasoning"])
            self.assertNotIn(win._setup_scroller, list(self.ancestors(win._start_button)))
            self.assertNotIn(win._setup_scroller, list(self.ancestors(win._start_hint)))
            self.assertIs(
                win._start_button.get_parent().get_parent(),
                win._setup_scroller.get_parent(),
            )
            self.assertIs(win._start_hint.get_parent(), win._start_button.get_parent())
            win.destroy()

    def test_models_list_grows_and_start_footer_is_inline(self) -> None:
        win = self.ready_window()
        self.assertEqual(win._models_scroll.get_min_content_height(), 96)
        self.assertEqual(win._models_scroll.get_max_content_height(), 200)
        self.assertFalse(win._models_scroll.get_vexpand())
        self.assertTrue(win._models_scroll.get_propagate_natural_height())
        self.assertTrue(win._start_hint.get_wrap())
        self.assertEqual(win._start_hint.get_wrap_mode(), Pango.WrapMode.WORD_CHAR)
        self.assertIs(win._start_button.get_next_sibling(), win._start_hint)
        self.assertEqual(win._start_button.get_parent().get_orientation(), Gtk.Orientation.HORIZONTAL)
        page = self.scroll_child(win._setup_scroller)
        sections = []
        child = page.get_first_child()
        while child is not None:
            sections.append(child)
            child = child.get_next_sibling()
        models = next(section for section in sections if self.find_label(section, "Models") is not None)
        settings = next(section for section in sections if self.find_label(section, "Test settings") is not None)
        self.assertLess(sections.index(models), sections.index(settings))
        self.assertNotIn(win._setup_scroller, list(self.ancestors(win._start_button)))

    def test_first_model_and_start_fit_the_default_viewport(self) -> None:
        win = self.ready_window()
        win._handle_models_ok([DiscoveredModel("model-a"), DiscoveredModel("model-b")], win._discovery_scope())
        win.set_default_size(1000, 760)
        win.present()
        self.pump_until(
            lambda: win.get_width() == 1000 and win.get_height() == 760,
            "default viewport size",
        )
        row = win._model_rows[0]
        self.assertIsNotNone(row)
        exported, bounds = row.compute_bounds(win._setup_scroller)
        self.assertTrue(exported)
        self.assertGreaterEqual(bounds.get_y(), 0.0)
        self.assertLessEqual(
            bounds.get_y() + bounds.get_height(), win._setup_scroller.get_height()
        )
        exported, bounds = win._start_button.compute_bounds(win)
        self.assertTrue(exported)
        self.assertGreaterEqual(bounds.get_y(), 0.0)
        self.assertLessEqual(bounds.get_y() + bounds.get_height(), win.get_height())

    def test_protocol_guidance_sits_with_base_url_and_protocol(self) -> None:
        win = self.ready_window()
        self.assertEqual(
            win._base_url_hint.get_text(),
            "Enter the API root, usually ending in /v1.",
        )
        self.assertEqual(
            win._protocol_help.get_text(),
            "Most endpoints use Chat Completions; choose Responses only when the endpoint requires it.",
        )

    def test_result_panes_fit_row_counts(self) -> None:
        win = self.ready_window()
        base = parsed()
        for mode in ("latency", "fingerprints"):
            for count in (0, 1, 2, 5):
                with self.subTest(mode=mode, count=count):
                    models = [f"model-{index}" for index in range(count)]
                    if mode == "latency":
                        win._selected_models = models
                        win._records = [RunRecord(model, 1, stream_result()) for model in models]
                        win._rebuild_results()
                    else:
                        win._detection_results = [replace(base, model=model) for model in models]
                        win._rebuild_fingerprints()
                    pane = win._result_panes_by_mode[mode]
                    header_height = pane.header_scroll.get_min_content_height()
                    table_height = pane.results_scroll.get_min_content_height()
                    self.assertGreater(header_height, 0)
                    self.assertEqual(table_height == 0, count == 0)
                    self.assertGreaterEqual(pane.get_position(), header_height + table_height)


    def test_speed_reading_area_shares_one_scroller(self) -> None:
        win = self.ready_window()
        scroller = win._speed_reading_scroll
        self.assertEqual(scroller.get_policy(), (Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC))
        self.assertTrue(scroller.get_vexpand())
        self.assertEqual(scroller.get_min_content_height(), 64)
        self.assertFalse(scroller.get_has_frame())
        reading = self.scroll_child(scroller)
        self.assertIs(reading.get_first_child(), win._speed_finding_heading)
        self.assertIs(win._speed_finding_heading.get_next_sibling(), win._speed_interpretation)
        self.assertIs(win._speed_interpretation.get_next_sibling(), win._detail_label)
        self.assertIs(win._detail_label.get_next_sibling(), win._speed_technical)
        self.assertIs(win._speed_technical.get_child(), win._speed_technical_label)
        self.assertFalse(win._detail_label.has_css_class("monospace"))
        self.assertTrue(win._speed_technical_label.has_css_class("monospace"))
        for label in (win._detail_label, win._speed_technical_label):
            self.assertTrue(label.get_wrap())
            self.assertEqual(label.get_wrap_mode(), Pango.WrapMode.WORD_CHAR)
            self.assertTrue(label.get_selectable())
        self.assertIsInstance(win._fp_technical.get_child(), Gtk.TextView)
        evidence_scroll = next(widget for widget in self.ancestors(win._fp_technical)
                               if isinstance(widget, Gtk.ScrolledWindow))
        self.assertTrue(evidence_scroll.get_vexpand())
        self.assertEqual(evidence_scroll.get_min_content_height(), 64)
        self.assertFalse(evidence_scroll.get_has_frame())


    def test_expanded_technical_details_rebalance_and_clamp_result_panes(self) -> None:
        win = self.ready_window(mode="fingerprints")
        base = parsed()
        win._detection_results = [replace(base, model=f"model-{index}") for index in range(5)]
        win._rebuild_fingerprints()
        pane = win._result_panes_by_mode["fingerprints"]
        minimum = pane.header_scroll.get_min_content_height() + pane.results_scroll.get_min_content_height()
        before = pane.get_position()
        win._fp_technical.set_expanded(True)
        with mock.patch.object(pane, "get_height", return_value=700):
            win._fit_result_panes("fingerprints")
        self.assertEqual(pane.get_position(), before)
        with mock.patch.object(pane, "get_height", return_value=minimum + 10):
            win._fit_result_panes("fingerprints")
        self.assertEqual(pane.get_position(), minimum)
        self.assertIs(win._fp_finding_box.get_parent(), self.scroll_child(pane.get_end_child().get_first_child()))


    def test_reduced_width_panes_share_horizontal_adjustment(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win.set_default_size(820, 600)
            self.assertEqual(win.get_default_size(), (820, 600))
            for listbox in (win._results_list, win._fp_list):
                paned = listbox.get_ancestor(Gtk.Paned)
                self.assertIsNotNone(paned)
                self.assertFalse(paned.get_shrink_start_child())
                self.assertTrue(paned.get_shrink_end_child())
                self.assertTrue(paned.get_resize_start_child())
                self.assertTrue(paned.get_resize_end_child())
                upper = paned.get_start_child()
                lower = paned.get_end_child()
                self.assertIsNotNone(upper)
                self.assertIsNotNone(lower)
                scrollers = [
                    widget
                    for widget in self.descendants(upper)
                    if isinstance(widget, Gtk.ScrolledWindow)
                ]
                header_scroll = next(
                    item
                    for item in scrollers
                    if not isinstance(self.scroll_child(item), Gtk.ListBox)
                )
                list_scroll = next(
                    item
                    for item in scrollers
                    if isinstance(self.scroll_child(item), Gtk.ListBox)
                )
                self.assertIs(
                    header_scroll.get_hadjustment(), list_scroll.get_hadjustment()
                )
                self.assertEqual(
                    header_scroll.get_policy()[0], Gtk.PolicyType.EXTERNAL
                )
                self.assertEqual(
                    list_scroll.get_policy()[0], Gtk.PolicyType.AUTOMATIC
                )
                self.assertEqual(
                    header_scroll.get_policy()[1], Gtk.PolicyType.NEVER
                )
            win.destroy()

    def test_accessible_labels_descriptions_and_focusability(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            with self.accessible_calls() as calls:
                _app, win = self.make_window(state)
            search_label = self.accessible_value(
                calls, win._search, Gtk.AccessibleProperty.LABEL
            )
            self.assertEqual(search_label, "Filter models")
            self.assertEqual(
                self.accessible_value(calls, win._progress, Gtk.AccessibleProperty.LABEL),
                "Speed comparison progress",
            )
            self.assertEqual(
                self.accessible_value(calls, win._fp_progress, Gtk.AccessibleProperty.LABEL),
                "Fingerprint detection progress",
            )
            self.assertEqual(
                self.accessible_value(calls, win._detail_label, Gtk.AccessibleProperty.DESCRIPTION),
                "Speed comparison details",
            )
            self.assertEqual(
                self.accessible_value(
                    calls,
                    win._speed_technical_label,
                    Gtk.AccessibleProperty.DESCRIPTION,
                ),
                "Speed comparison technical details",
            )
            win._fp_technical.set_expanded(True)
            fp_detail = self.find_widget(
                win,
                lambda widget: isinstance(widget, Gtk.TextView)
                and widget.get_buffer() is win._fp_detail_buffer,
            )
            self.assertIsNotNone(fp_detail)
            self.assertEqual(
                self.accessible_value(
                    calls, fp_detail, Gtk.AccessibleProperty.LABEL
                ),
                "Fingerprint detection details",
            )
            self.assertEqual(
                self.accessible_value(
                    calls, win._start_button, Gtk.AccessibleProperty.DESCRIPTION
                ),
                "No models selected. " + win._start_hint.get_text(),
            )
            for widget in (
                win._start_button,
                win._fetch_button,
                win._forget_button,
                win._results_setup_button,
                win._fp_setup_button,
                win._speed_interpretation,
                win._fp_interpretation,
                win._run_status,
                win._fp_status,
            ):
                self.assertTrue(widget.get_focusable())
            win.destroy()

    def test_native_labels_remain_associated_with_their_inputs(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            associations = {
                "Task": win._test_type,
                "Profile": win._profile_dropdown,
                "Name": win._name_entry,
                "Base URL": win._base_entry,
                "API key": win._key_entry,
                "Prompt": win._prompt_view,
                "Runs per model": win._runs_spin,
                "Max tokens": win._max_tokens_spin,
                "Stall timeout (s)": win._stall_spin,
                "Max duration (s)": win._duration_spin,
                "Rounds requested": win._rounds_spin,
                "Timeout (s)": win._detection_timeout_spin,
            }
            for text, widget in associations.items():
                win._test_type.set_selected(0 if widget in (win._rounds_spin, win._detection_timeout_spin) else 1)
                win._connection_expander.set_expanded(True)
                win._advanced.set_expanded(True)
                label = self.find_label(win, text)
                self.assertIsNotNone(label, text)
                self.assertIs(label.get_mnemonic_widget(), widget, text)
                self.assertTrue(label.get_use_underline(), text)
                activated = []
                handler = widget.connect("mnemonic-activate", lambda *_: activated.append(True) or True)
                try:
                    self.assertTrue(label.mnemonic_activate(False), text)
                finally:
                    widget.disconnect(handler)
                self.assertEqual(activated, [True], text)
            win.destroy()

    def test_essential_guidance_uses_normal_theme_contrast(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            for widget in (
                win._start_hint,
                win._mode_hint,
                win._key_status,
                win._profile_caption,
                win._connection_status,
                win._models_status,
                win._run_status,
                win._fp_status,
                win._speed_interpretation,
                win._fp_interpretation,
                win._models_placeholder.get_child(),
            ):
                self.assertFalse(widget.has_css_class("dim-label"))
            win.destroy()

    def test_fingerprint_header_tooltips_and_long_value_tooltips(self) -> None:
        with self.accessible_calls() as calls:
            win = self.ready_window(mode="fingerprints")
        content = win._fp_content_stack.get_child_by_name("content")
        self.assertEqual(
            self.find_label(content, "Rounds scored").get_tooltip_text(),
            "Rounds producing a ranking / requested rounds.",
        )
        self.assertEqual(
            self.find_label(content, "Latest candidate").get_tooltip_text(),
            "First candidate in the latest scored round.",
        )
        probability_header = self.find_label(content, "Probability\nwithin library")
        self.assertIsNotNone(probability_header)
        self.assertEqual(
            probability_header.get_tooltip_text(),
            "Probability within the fingerprint library; unavailable without three valid samples and a calibrated ranking. Calibration converts a candidate's score into a probability among the models in that library, not among all possible models.",
        )
        self.assertEqual(
            self.accessible_value(
                calls, probability_header, Gtk.AccessibleProperty.LABEL
            ),
            "Probability within the fingerprint library",
        )

        long_model = "m" * 160
        win._rebuild_models([long_model])
        checkbox = win._model_checkboxes[0]
        child = self.find_widget(checkbox, lambda widget: isinstance(widget, Gtk.Label))
        self.assertIsNotNone(child)
        self.assertEqual(child.get_ellipsize(), Pango.EllipsizeMode.END)
        self.assertEqual(child.get_max_width_chars(), 60)
        self.assertEqual(checkbox.get_tooltip_text(), long_model)

        win._selected_models = [long_model]
        win._records = [RunRecord(long_model, 1, stream_result())]
        win._rebuild_results()
        row = win._results_list.get_row_at_index(0)
        row_label = self.find_widget(
            row, lambda widget: isinstance(widget, Gtk.Label) and widget.get_text() == long_model
        )
        self.assertIsNotNone(row_label)
        self.assertEqual(row_label.get_ellipsize(), Pango.EllipsizeMode.END)
        self.assertEqual(row_label.get_tooltip_text(), long_model)

        long_candidate = "c" * 160
        round_ = scored_round()
        round_["analysis"]["results"][0]["display_name"] = long_candidate
        win._detection_results = [parsed([round_])]
        win._rebuild_fingerprints()
        self.assertIn(long_candidate, self.buffer_text(win._fp_detail_buffer))
        fp_row = win._fp_list.get_row_at_index(0)
        candidate_label = self.find_widget(
            fp_row,
            lambda widget: isinstance(widget, Gtk.Label)
            and widget.get_text() == long_candidate,
        )
        self.assertIsNotNone(candidate_label)
        self.assertEqual(candidate_label.get_ellipsize(), Pango.EllipsizeMode.END)
        self.assertEqual(candidate_label.get_tooltip_text(), long_candidate)
        self.assertEqual(fp_row.get_child().get_child_at(1, 0).get_tooltip_text(),
                         "1 of 2 requested rounds produced a ranking.")

    def test_speed_summary_has_five_columns_without_losing_detail_measurements(self) -> None:
        win = self.ready_window()
        content = win._results_content_stack.get_child_by_name("content")
        self.assertEqual([column[0] for column in window.COLUMNS],
                         ["Model", "Runs", "Time to first text (ms)", "Total duration (s)", "Tokens/s"])
        for title, _width, tooltip in window.COLUMNS:
            label = self.find_label(content, title)
            self.assertIsNotNone(label)
            self.assertEqual(label.get_tooltip_text(), tooltip or None)
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        grid = win._results_list.get_row_at_index(0).get_child()
        self.assertIsNone(grid.get_child_at(5, 0))
        detail = win._detail_label.get_text()
        self.assertIn("response: Hello", detail)
        self.assertIn("First text: 100.0 ms · Total: 0.500 s · Tokens/s: 6.0", detail)
        self.assertNotIn("decode tok/s", detail)
        self.assertNotIn("First byte", detail)
        self.assertFalse(win._speed_technical.get_expanded())
        technical = win._speed_technical_label.get_text()
        for value in ("First byte 80.0 ms", "Time to first text 100.0 ms", "Tokens 3",
                      "decode tok/s 6.0", "Stream-gaps p50 20.0 ms, p95 20.0 ms, max 20.0 ms",
                      "finish_reason=stop"):
            self.assertIn(value, technical)
        win._records = [RunRecord("model-a", 1, stream_result("error", ttft_ms=None))]
        win._rebuild_results()
        self.assertIn("First text: — ms · Total: 0.500 s · Tokens/s: —", win._detail_label.get_text())

    def test_accessible_rows_keep_full_names_column_context_and_units(self) -> None:
        win = self.ready_window()
        model = "endpoint-model-" + "m" * 160
        candidate = "candidate-" + "c" * 160
        win._selected_models = [model]
        win._speed_runs = 1
        win._records = [RunRecord(model, 1, stream_result())]
        round_ = scored_round()
        round_["analysis"]["results"][0]["display_name"] = candidate
        win._detection_results = [parsed([round_])]
        with self.accessible_calls() as calls:
            win._rebuild_results()
            win._rebuild_fingerprints()
        speed = self.accessible_value(calls, win._results_list.get_row_at_index(0), Gtk.AccessibleProperty.LABEL)
        for text in (model, "Time to first text: 100.0 ms", "Total duration: 0.500 s",
                     "Tokens/s: 6.0", "Successful runs: 1 of 1 planned", "Attempted: 1", "Failed: 0", "Not run: 0"):
            self.assertIn(text, speed)
        fingerprint = self.accessible_value(calls, win._fp_list.get_row_at_index(0), Gtk.AccessibleProperty.LABEL)
        for text in ("selected-model", candidate, "Rounds: 1 of 2 produced a ranking",
                     "Evidence status: Round 1 complete", "Probability within the fingerprint library: 75%"):
            self.assertIn(text, fingerprint)

    def test_empty_state_buttons_are_centered_native_actions(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            for stack in (win._results_content_stack, win._fp_content_stack):
                empty = stack.get_child_by_name("empty")
                self.assertEqual(empty.get_valign(), Gtk.Align.CENTER)
                self.assertEqual(empty.get_halign(), Gtk.Align.CENTER)
                button = self.find_widget(empty, lambda widget: isinstance(widget, Gtk.Button))
                self.assertIsNotNone(button)
                self.assertEqual(button.get_halign(), Gtk.Align.CENTER)
            win.destroy()

    def test_measured_tables_keep_two_rows_with_expanded_evidence_at_supported_sizes(self) -> None:
        for width, height in ((1000, 760), (900, 700), (820, 600)):
            for mode, page_name in (("fingerprints", "fingerprints"), ("latency", "results"), ("reasoning", "reasoning")):
                with self.subTest(size=(width, height), mode=mode):
                    win = self.ready_window(mode=mode)
                    models = ["long-model-" + "x" * 100 + str(index) for index in range(3)]
                    if mode == "fingerprints":
                        win._detection_results = [replace(parsed(), model=model) for model in models]
                        win._rebuild_fingerprints()
                        win._fp_technical.set_expanded(True)
                        rows = win._detection_rows
                    elif mode == "latency":
                        win._selected_models = models
                        win._records = [RunRecord(model, 1, replace(stream_result(), content="long answer\n" * 100)) for model in models]
                        win._rebuild_results()
                        win._speed_technical.set_expanded(True)
                        rows = win._result_rows
                    else:
                        pair = ReasoningVariant('{"enable_thinking":false}', '{"enable_thinking":true}')
                        win._reasoning_variants = {model: (pair,) for model in models}
                        win._handle_models_ok([DiscoveredModel(model) for model in models], win._discovery_scope())
                        win._reasoning_eligibility = win._editable_reasoning(models)
                        win._rebuild_reasoning()
                        win._reasoning_technical.set_expanded(True)
                        win._reasoning_evidence_expander.set_expanded(True)
                        rows = win._reasoning_model_rows
                    win._stack.set_visible_child_name(page_name)
                    win.set_default_size(width, height)
                    win.present()
                    pane = win._result_panes_by_mode[mode]
                    self.pump_until(lambda: pane.get_height() > 0 and pane.results_scroll.get_height() > 0, "result allocation")
                    win._fit_result_panes(mode)
                    self.pump_until(lambda: pane.results_scroll.get_height() >= pane.results_scroll.get_min_content_height(), "minimum table allocation")
                    self.assertEqual((win.get_width(), win.get_height()), (width, height))
                    self.assertGreaterEqual(pane.header_scroll.get_height(), pane.header_scroll.get_min_content_height())
                    for row in list(rows.values())[:2]:
                        valid, bounds = row.compute_bounds(pane.results_scroll)
                        self.assertTrue(valid)
                        self.assertGreaterEqual(bounds.get_y(), 0)
                        self.assertLessEqual(bounds.get_y() + bounds.get_height(), pane.results_scroll.get_height())
                    win.destroy()


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ProvenanceAndActionTests(UITestCase):
    def test_speed_snapshot_is_primitive_frozen_and_matches_worker_configuration(self) -> None:
        win = self.ready_window(key="never-copy-this-key", prompt="  Full original prompt\nwith a second line  ")
        win._base_entry.set_text("https://user:password@first.test/v1?token=private#fragment")
        win._runs_spin.set_value(3)
        win._max_tokens_spin.set_value(128)
        win._stall_spin.set_value(25)
        win._duration_spin.set_value(90)
        win._usage_check.set_active(False)
        observed = []
        def worker(models, endpoint, key, config):
            observed.append((win._snapshots["latency"], models, endpoint, key, config))
        with mock.patch.object(win, "_run_worker", side_effect=worker):
            win._begin_selected_test()
            self.pump_until(lambda: bool(observed), "snapshot captured before worker")
        snapshot, models, endpoint, key, config = observed[0]
        self.assertIs(snapshot, win._snapshots["latency"])
        self.assertEqual(models, ["model-a", "model-b"])
        self.assertEqual(key, "never-copy-this-key")
        self.assertEqual(snapshot.endpoint, "https://first.test/v1")
        self.assertIsInstance(snapshot.profile_name, str)
        self.assertIsInstance(snapshot.endpoint, str)
        models.append("worker-local-change")
        self.assertEqual(snapshot.models, ("model-a", "model-b"))
        models.pop()
        self.assertEqual(snapshot.profile_name, "First")
        self.assertEqual(snapshot.models, tuple(models))
        self.assertEqual(snapshot.settings, (
            ("Protocol", "Chat Completions"),
            ("Prompt", config.prompt), ("Runs per model", config.runs), ("Max tokens", config.max_tokens),
            ("Stall timeout (s)", config.stall_timeout_s), ("Max duration (s)", config.max_duration_s),
            ("Request token usage", config.request_usage),
        ))
        self.assertEqual((config.prompt, config.runs, config.max_tokens, config.stall_timeout_s,
                          config.max_duration_s, config.request_usage),
                         ("Full original prompt\nwith a second line", 3, 128, 25.0, 90.0, False))
        self.assertEqual(endpoint, "https://user:password@first.test/v1?token=private#fragment")
        self.assertTrue(all(type(value) in (str, int, float, bool) for _, value in snapshot.settings))
        with self.assertRaises(FrozenInstanceError):
            snapshot.profile_name = "Changed"
        summary, disclosure, detail = win._provenance["latency"]
        self.assertTrue(summary.get_visible())
        self.assertTrue(summary.get_text().startswith("Original test:"))
        self.assertTrue(disclosure.get_visible())
        self.assertFalse(disclosure.get_expanded())
        original = (summary.get_text(), detail.get_text())
        for secret in ("never-copy-this-key", "user:password", "token=private", "#fragment"):
            self.assertNotIn(secret, repr(snapshot) + "\n".join(original))
        win._queue_active = False
        win._prompt_view.get_buffer().set_text("Edited prompt")
        win._name_entry.set_text("Renamed")
        win._base_entry.set_text("https://changed.test/v2")
        self.assertTrue(win._commit_current_profile())
        win._on_delete_choice(mock.Mock(choose_finish=mock.Mock(return_value=1)), None)
        self.assertEqual((summary.get_text(), detail.get_text()), original)
        self.assertIs(win._snapshots["latency"], snapshot)
        self.assertNotEqual(win._current_profile.id, "a" * 32)

    def test_fingerprint_snapshot_matches_session_and_retains_speed_provenance(self) -> None:
        win = self.ready_window(mode="fingerprints", key="private-fingerprint-key")
        win._capture_snapshot("latency", "https://old.test/v1", ["old-model"], (("Prompt", "Old prompt"),))
        speed_before = win._snapshots["latency"]
        win._rounds_spin.set_value(2)
        win._detection_timeout_spin.set_value(45)
        captured = []
        class Session(FakeFingerprintSession):
            def __init__(self, *args):
                captured.append(win._snapshots["fingerprints"])
                super().__init__(*args)
        with mock.patch.object(window, "FingerprintSession", Session):
            win._begin_selected_test()
        snapshot = win._snapshots["fingerprints"]
        self.assertIs(captured[0], snapshot)
        self.assertIs(win._snapshots["latency"], speed_before)
        session = win._fingerprint_session
        models, endpoint, key, config, _emit = session.args
        self.assertTrue(session.started)
        self.assertEqual(snapshot.models, tuple(models))
        self.assertEqual(snapshot.endpoint, endpoint)
        self.assertEqual(key, "private-fingerprint-key")
        self.assertEqual((config.rounds, config.timeout_s), (2, 45))
        self.assertEqual(config.protocol, "chat-completions")
        self.assertEqual(snapshot.settings, (
            ("Protocol", "Chat Completions"),
            ("Rounds requested", 2), ("Per-response timeout (s)", 45), ("Samples per round", 3),
            ("Parallel responses", 1), ("Update check", False),
        ))
        self.assertNotIn(key, repr(snapshot) + win._provenance["fingerprints"][2].get_text())
        self.assertIn(
            "Rounds requested: 2", win._provenance["fingerprints"][2].get_text()
        )
        win._queue_active = False
        win._rounds_spin.set_value(7)
        win._selected_models.append("later-model")
        self.assertEqual(dict(snapshot.settings)["Rounds requested"], 2)
        self.assertEqual(snapshot.models, ("model-a", "model-b"))

    def test_result_actions_validate_current_setup_and_use_replacement_path(self) -> None:
        win = self.ready_window()
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        win._update_controls()
        run, change, back = win._result_actions["latency"][:3]
        self.assertEqual([button.get_label() for button in (run, change, back)],
                         ["Replace results and run", "Change models", "Back to Setup"])
        self.assertIn("Runs current Setup, not the original test settings", run.get_tooltip_text())
        worker = self.patch_worker(win)
        win._base_entry.set_text("bad")
        run.emit("clicked")
        self.assertIsNone(win._replacement_dialog)
        worker.assert_not_called()
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        self.assertEqual(win._start_hint.get_text(), URL_ERROR)
        win._base_entry.set_text("https://first.test/v1")
        win._prompt_view.get_buffer().set_text("Current setup prompt")
        run.emit("clicked")
        dialog = win._replacement_dialog
        self.assertIsNotNone(dialog)
        self.answer_replacement(dialog, True)
        self.pump_until(lambda: worker.called, "rerun worker")
        self.assertEqual(worker.call_args.args[3].prompt, "Current setup prompt")
        win._queue_active = False

    def test_actions_guard_work_and_decisions_and_change_models_discovers(self) -> None:
        win = self.ready_window()
        for busy in ("_queue_active", "_replacement_pending"):
            setattr(win, busy, True)
            win._update_controls()
            for buttons in win._result_actions.values():
                self.assertTrue(all(not button.get_sensitive() for button in buttons))
            with mock.patch.object(win, "_on_start") as start, mock.patch.object(win, "_on_fetch") as fetch:
                for action in ("run", "models", "setup"):
                    win._result_action("fingerprints", action)
            start.assert_not_called()
            fetch.assert_not_called()
            self.assertEqual(win._test_type_value(), "latency")
            setattr(win, busy, False)
        win._update_controls()
        with mock.patch.object(win._model_checkboxes[0], "grab_focus") as focus, mock.patch.object(win, "_on_fetch") as fetch:
            win._result_action("fingerprints", "models")
        focus.assert_called()
        fetch.assert_not_called()
        self.assertEqual(win._test_type_value(), "fingerprints")
        win._rebuild_models([])
        with mock.patch.object(win._fetch_button, "grab_focus") as focus, mock.patch.object(win, "_on_fetch") as fetch:
            win._result_action("latency", "models")
        focus.assert_called()
        fetch.assert_called_once_with(win._fetch_button)
        with mock.patch.object(win, "_on_start") as start, mock.patch.object(win, "_on_fetch") as fetch:
            win._result_action("fingerprints", "setup")
        start.assert_not_called()
        fetch.assert_not_called()
        self.assertEqual(win._test_type_value(), "fingerprints")
        self.assertEqual(win._stack.get_visible_child_name(), "setup")

    def test_result_shortcuts_are_registered_and_guarded(self) -> None:
        win = self.ready_window()
        app = win.get_application()
        self.assertEqual(app.get_accels_for_action("win.run-again"), ["<Control>r"])
        self.assertEqual(app.get_accels_for_action("win.change-models"), ["<Control>m"])
        self.assertEqual(app.get_accels_for_action("win.back-to-setup"), ["<Alt>Left"])
        self.assertEqual(app.get_accels_for_action("win.copy-results"), ["<Shift><Control>c"])
        self.assertEqual(win._shortcut_label("run-again", "F2"), "Ctrl+R")
        self.assertEqual(win._shortcut_label("missing-action", "F2"), "F2")
        run, change, back = win._result_actions["latency"][:3]
        self.assertIn("(Ctrl+R)", run.get_tooltip_text())
        self.assertIn("(Ctrl+M)", change.get_tooltip_text())
        self.assertIn("Return to Setup without starting a test.", back.get_tooltip_text())
        self.assertIn("(Alt+Left)", back.get_tooltip_text())
        self.assertIn("(Shift+Ctrl+C)", win._result_actions["latency"][-1].get_tooltip_text())

        win._update_controls()
        with mock.patch.object(win, "_result_action") as action:
            win._activate_result_shortcut("run")
        action.assert_not_called()

        win._stack.set_visible_child_name("results")
        with mock.patch.object(win, "_result_action") as action:
            win._activate_result_shortcut("run")
        action.assert_called_once_with("latency", "run")

        win._queue_active = True
        with mock.patch.object(win, "_result_action") as action:
            win._activate_result_shortcut("run")
        action.assert_not_called()
        win._queue_active = False

        win._replacement_pending = True
        with mock.patch.object(win, "_result_action") as action:
            win._activate_result_shortcut("models")
        action.assert_not_called()
        win._replacement_pending = False

    def test_responses_speed_always_requests_usage(self) -> None:
        for protocol_index, usage_active, expected in ((1, False, True), (0, False, False)):
            with self.subTest(protocol=protocol_index):
                win = self.ready_window()
                win._protocol_dropdown.set_selected(protocol_index)
                win._usage_check.set_active(usage_active)
                observed = []
                with mock.patch.object(
                    win, "_run_worker", side_effect=lambda *args: observed.append(args)
                ):
                    win._begin_selected_test()
                    self.pump_until(lambda: bool(observed), "speed worker start")
                config = observed[0][3]
                self.assertEqual(config.request_usage, expected)
                self.assertEqual(
                    dict(win._snapshots["latency"].settings)["Request token usage"],
                    expected,
                )
                win._queue_active = False

    def test_result_reports_freeze_settings_redact_keys_and_exclude_private_text(self) -> None:
        key = "original-private-key"
        win = self.ready_window(key=key, prompt="private full prompt")
        win._capture_snapshot("latency", "https://user:password@first.test/v1?token=private#secret",
                              ["model-a", "model-b", "not-run"], win._current_test_settings("latency"))
        win._snapshots["latency"] = replace(win._snapshots["latency"], profile_name=f"Profile {key}")
        win._records = [RunRecord("model-a", 1, replace(stream_result(), content="private generated answer")),
                        RunRecord("model-b", 1, stream_result("error", error="private error", http_status=500, ttft_ms=None))]
        win._waiting_states["latency"] = {"not-run": "Not run"}
        original = win._result_report("latency")
        win._keys.clear()
        win._key_entry.set_text("new-key")
        win._prompt_view.get_buffer().set_text("edited setup prompt")
        win._base_entry.set_text("https://edited.test/v3")
        self.assertEqual(win._result_report("latency"), original)
        for secret in (key, "user:password", "token=private", "#secret", "private full prompt",
                       "private generated answer", "private error", "edited setup prompt", "edited.test"):
            self.assertNotIn(secret, original)
        self.assertIn("[redacted]", original)
        self.assertIn("model-b", original)
        self.assertIn("not-run", original)
        self.assertIn("First text: — ms", original)
        self.assertIn("not answer quality", original)

    def test_fingerprint_and_reasoning_reports_keep_unknown_evidence_and_all_models(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._capture_snapshot("fingerprints", "https://first.test/v1", ["model-a", "not-run"],
                              win._current_test_settings("fingerprints"))
        win._detection_results = [replace(parsed(), model="model-a")]
        report = win._result_report("fingerprints")
        self.assertIn("Probability within library", report)
        self.assertIn("not verified upstream identity", report)
        self.assertIn("not-run\nEvidence: no result returned", report)
        win._capture_snapshot("reasoning", "https://first.test/v1", ["model-a", "blocked"],
                              (("Prompt suite", "fixed suite"), ("Prompts", "PRIVATE PROMPTS"),
                               ("model-a Metadata JSON", "PRIVATE METADATA")))
        win._reasoning_variants = {"model-a": (ReasoningVariant('{"enable_thinking":false}', '{"enable_thinking":true}'),)}
        report = win._result_report("reasoning")
        self.assertIn("enable_thinking", report)
        self.assertIn("Off acceptance: Unknown", report)
        self.assertIn("On finding: Inconclusive", report)
        self.assertIn("blocked\nNo control evidence", report)
        self.assertNotIn("PRIVATE PROMPTS", report)
        self.assertNotIn("PRIVATE METADATA", report)

    def test_copy_report_failure_preserves_evidence_and_announces_recovery(self) -> None:
        win = self.ready_window()
        self.assertFalse(win._result_actions["latency"][-1].get_sensitive())
        win._capture_snapshot("latency", "https://first.test/v1", ["model-a"], win._current_test_settings("latency"))
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._update_controls()
        self.assertTrue(win._result_actions["latency"][-1].get_sensitive())
        clipboard = mock.Mock()
        with mock.patch.object(win, "get_clipboard", return_value=clipboard), mock.patch.object(win, "_announce_status") as announce:
            win._copy_result_report("latency")
            clipboard.set.assert_called_once_with(win._result_report("latency"))
            announce.assert_called_with("Copied result report to clipboard.")
            clipboard.set.side_effect = RuntimeError("clipboard unavailable")
            win._copy_result_report("latency")
            announce.assert_called_with("Failed to copy result report.")
        self.assertEqual(len(win._records), 1)
        win._queue_active = True
        win._update_controls()
        self.assertFalse(win._result_actions["latency"][-1].get_sensitive())

    def test_copy_feedback_visible_then_clears(self) -> None:
        win = self.ready_window()
        win._capture_snapshot("latency", "https://first.test/v1", ["model-a"], win._current_test_settings("latency"))
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._update_controls()
        feedback = win._copy_feedback["latency"]
        self.assertFalse(feedback.get_visible())
        clipboard = mock.Mock()
        with mock.patch.object(win, "get_clipboard", return_value=clipboard), mock.patch.object(window.GLib, "timeout_add", return_value=0):
            win._copy_result_report("latency")
            clipboard.set.assert_called_once_with(win._result_report("latency"))
            self.assertTrue(feedback.get_visible())
            self.assertEqual(feedback.get_text(), "Copied report to clipboard.")
            self.assertFalse(win._copy_feedback["fingerprints"].get_visible())
            self.assertEqual(win._clear_copy_feedback("latency"), GLib.SOURCE_REMOVE)
            self.assertFalse(feedback.get_visible())
            self.assertEqual(feedback.get_text(), "")
            self.assertNotIn("latency", win._copy_feedback_sources)
            clipboard.set.side_effect = RuntimeError("clipboard unavailable")
            win._copy_result_report("latency")
            self.assertTrue(feedback.get_visible())
            self.assertEqual(feedback.get_text(), "Failed to copy result report.")
            win._clear_copy_feedback("latency")
        self.assertEqual(len(win._records), 1)

    def test_duplicate_profile_ordinals_and_full_safe_tooltip_refresh(self) -> None:
        long_name = "Long profile " + "x" * 160
        profiles = [
            Profile("a" * 32, "Duplicate", "https://user:pass@same.test/v1?key=private#fragment"),
            Profile("b" * 32, "Duplicate", "https://same.test/v1"),
            Profile("c" * 32, "Duplicate", "https://other.test/v2"),
            Profile("d" * 32, long_name, "https://long.test/v1"),
        ]
        state = FakeState(profiles)
        with self.patches(state):
            _app, win = self.make_window(state)
            model = win._profile_dropdown.get_model()
            self.assertEqual([model.get_string(index) for index in range(4)], [
                "Duplicate — same.test/v1 (1)", "Duplicate — same.test/v1 (2)",
                "Duplicate — other.test/v2", long_name,
            ])
            self.assertEqual(win._profile_dropdown.get_tooltip_text(), "Duplicate\nhttps://same.test/v1")
            win._profile_dropdown.set_selected(3)
            self.assertEqual(win._profile_dropdown.get_tooltip_text(), f"{long_name}\nhttps://long.test/v1")
            selected = win._current_profile.id
            win._name_entry.set_text("Renamed")
            win._base_entry.set_text("https://user:pass@edited.test/v3?key=private#fragment")
            self.assertTrue(win._commit_current_profile())
            self.assertEqual(win._current_profile.id, selected)
            self.assertEqual(win._profile_dropdown.get_selected(), 3)
            self.assertEqual(win._profile_dropdown.get_model().get_string(3), "Renamed")
            self.assertEqual(win._profile_dropdown.get_tooltip_text(), "Renamed\nhttps://edited.test/v3")


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class SelectionContrastTests(UITestCase):
    def test_breeze_repair_and_passing_adwaita_are_decided_from_contrast(self) -> None:
        white, black = (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)
        breeze = tuple(component / 255 for component in (0x3D, 0xAE, 0xE9))
        adwaita = tuple(component / 255 for component in (0x15, 0x53, 0x9E))
        self.assertAlmostEqual(window._contrast(breeze, white), 2.49, places=2)
        self.assertAlmostEqual(window._contrast(adwaita, white), 7.60, places=2)
        self.assertEqual(window._selection_foreground(breeze, white, (white, black)), black)
        self.assertIsNone(window._selection_foreground(adwaita, white, (black,)))
        self.assertIsNone(window._selection_foreground(breeze, white, (white,)))
        self.assertIsNone(window._selection_foreground(breeze, white, ()))

    def test_theme_refresh_clears_override_on_passing_or_unresolved_colors(self) -> None:
        win = self.ready_window()
        colors = {
            "theme_selected_bg_color": tuple(value / 255 for value in (61, 174, 233)),
            "theme_selected_fg_color": (1.0, 1.0, 1.0),
            "theme_text_color": (0.0, 0.0, 0.0), "theme_base_color": (1.0, 1.0, 1.0),
        }
        with mock.patch.object(win, "_theme_color", side_effect=colors.get), \
                mock.patch.object(win, "_active_theme_name", return_value="Adwaita"), \
                mock.patch.object(win._selection_provider, "load_from_string") as load:
            win._refresh_selection_contrast()
            css = load.call_args.args[0]
            self.assertEqual(css, f"{window.COMPACT_TABS_CSS}\n.{win._selection_class} row:selected label {{ color: rgb(0, 0, 0); }}")
            for listbox in (win._results_list, win._fp_list, win._reasoning_list, win._reasoning_variant_list):
                self.assertTrue(listbox.has_css_class(win._selection_class))
            colors["theme_selected_bg_color"] = tuple(value / 255 for value in (21, 83, 158))
            win._refresh_selection_contrast()
            load.assert_called_with(window.COMPACT_TABS_CSS)
            colors["theme_selected_bg_color"] = None
            win._refresh_selection_contrast()
            load.assert_called_with(window.COMPACT_TABS_CSS)
            colors["theme_selected_bg_color"] = (0.0, 0.0, 0.0)
            colors["theme_selected_fg_color"] = None
            win._refresh_selection_contrast()
            load.assert_called_with(window.COMPACT_TABS_CSS)



    def test_breeze_scrollbar_minimums_are_scoped_to_the_window(self) -> None:
        win = self.ready_window()
        self.assertTrue(win.has_css_class(win._window_css_class))
        expected = (
            f"{window.COMPACT_TABS_CSS}\n"
            f".{win._window_css_class} scrollbar.vertical slider {{ min-width: 8px; }}\n"
            f".{win._window_css_class} scrollbar.horizontal slider {{ min-height: 8px; }}"
        )
        for theme in ("Breeze", "Breeze-Dark"):
            with self.subTest(theme=theme), \
                    mock.patch.object(win, "_active_theme_name", return_value=theme), \
                    mock.patch.object(win, "_theme_color", return_value=None), \
                    mock.patch.object(win._selection_provider, "load_from_string") as load:
                win._refresh_selection_contrast()
                load.assert_called_once_with(expected)


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class LoopbackUiTests(UITestCase):
    def start_loopback_window(self, key: str):
        server, base_url = start_server()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        proxy = mock.patch.dict(
            os.environ,
            {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"},
        )
        proxy.start()
        self.addCleanup(proxy.stop)
        state = FakeState(
            [Profile("c" * 32, "Loopback", base_url)],
            LastConfig(profile_id="c" * 32, test_type="latency"),
        )
        _app, win = self.patched_window(state)
        self.pump_until(lambda: win._keys_loaded, "saved keys")
        win._key_entry.set_text(key)
        win._fetch_button.emit("clicked")
        self.pump_until(
            lambda: win._models_fetched and not win._fetching,
            f"models ({win._models_status.get_text()})",
        )
        for box in win._model_checkboxes:
            box.set_active(True)
        win._runs_spin.set_value(1)
        win._test_type.set_selected(1)
        win._update_controls()
        return win

    def test_speed_loopback_worker_progress_and_results(self) -> None:
        win = self.start_loopback_window("test-key")
        self.assertEqual(win._checked_models(), ["mock-fast", "mock-slow"])
        self.assertTrue(win._start_button.get_sensitive())
        win._start_button.emit("clicked")

        self.assertEqual(win._stack.get_visible_child_name(), "results")
        self.assertTrue(win._progress.get_visible())
        self.assertEqual(win._progress.get_fraction(), 0.0)
        self.assertEqual(win._run_status.get_text(), "Starting speed comparison…")
        self.assertTrue(win._queue_active)

        self.pump_until(
            lambda: not win._queue_active
            and win._run_status.get_text().startswith("Finished:"),
            f"speed completion ({win._run_status.get_text()})",
        )
        self.assertEqual(
            win._run_status.get_text(),
            "Finished: 2 of 2 runs succeeded. Select a model to review its results.",
        )
        self.assertEqual(win._progress.get_fraction(), 1.0)
        self.assertFalse(win._progress.get_visible())
        self.assertEqual(len(win._records), 2)
        self.assertEqual(win._results_list.get_row_at_index(0).model_name, "mock-fast")
        self.assertEqual(win._results_list.get_row_at_index(1).model_name, "mock-slow")
        self.assertIsNone(win._start_requirement())
        self.assertTrue(win._start_button.get_sensitive())

        for index in range(2):
            row = win._results_list.get_row_at_index(index)
            win._results_list.select_row(row)
            win._on_result_selected(win._results_list, row)
            self.assertIn(row.model_name, win._detail_label.get_text())
        self.assertIn("Speed does not measure answer quality", win._speed_interpretation.get_text())

    def test_speed_loopback_auth_failure_keeps_completed_records(self) -> None:
        win = self.start_loopback_window("wrong-key")
        win._start_button.emit("clicked")
        self.pump_until(
            lambda: not win._queue_active and win._run_status.get_text().startswith("Stopped:"),
            f"auth completion ({win._run_status.get_text()})",
        )
        self.assertEqual(win._run_status.get_text(), AUTH_TEXT)
        self.assertTrue(win._run_status.get_visible())
        self.assertEqual(len(win._records), 1)
        self.assertEqual(win._results_list.get_row_at_index(0).model_name, "mock-fast")
        self.assertEqual(win._results_list.get_row_at_index(1).model_name, "mock-slow")
        self.assertFalse(win._progress.get_visible())

        first_row = win._results_list.get_row_at_index(0)
        win._results_list.select_row(first_row)
        win._on_result_selected(win._results_list, first_row)
        self.assertIn("HTTP 401", win._detail_label.get_text())
        second_row = win._results_list.get_row_at_index(1)
        win._results_list.select_row(second_row)
        win._on_result_selected(win._results_list, second_row)
        self.assertIn("No runs have finished yet.", win._speed_interpretation.get_text())


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ReasoningWorkflowTests(UITestCase):
    def ready_reasoning(self, *, claims=None, key="reasoning-test-key", config=None):
        win = self.ready_window(mode="reasoning", key=key, config=config)
        if claims is None:
            claims = {"model-a": ('{"mandatory":false,"supported_efforts":["none","high"]}',), "model-b": ()}
        win._handle_models_ok([DiscoveredModel(model, value) for model, value in claims.items()], win._discovery_scope())
        for box in win._model_checkboxes:
            box.set_active(True)
        return win

    def start_without_worker(self, win):
        patcher = mock.patch.object(win, "_run_reasoning_worker")
        worker = patcher.start()
        self.addCleanup(patcher.stop)
        win._start_button.emit("clicked")
        self.pump_until(lambda: worker.called, "reasoning worker start")
        return worker

    @staticmethod
    def evidence(*, tokens=0, content="Answer", reasoning="", status="ok", http=200,
                 complete=True, finish="stop", refused=False, signals=(), error=None):
        return replace(stream_result(status, http_status=http, error=error),
            content=content, reasoning=reasoning, reasoning_tokens=tokens,
            stream_complete=complete, finish_reason=finish, refused=refused, reasoning_signals=signals)

    def complete(self, win, *, off=0, on=8, reason="completed"):
        total = sum(len(variants) * len(PROMPTS) * 2 for variants in win._reasoning_variants.values())
        completed = 0
        for model, variants in win._reasoning_variants.items():
            for variant_index in range(len(variants)):
                for index in range(1, len(PROMPTS) + 1):
                    for mode, tokens in (("off", off), ("on", on)):
                        completed += 1
                        attempt = ReasoningAttempt(
                            model=model,
                            variant_index=variant_index,
                            prompt_index=index,
                            mode=mode,
                            result=self.evidence(tokens=tokens, reasoning="Reported reasoning" if tokens else ""),
                        )
                        win._handle_reasoning_progress(
                            ReasoningProgress(
                                kind="probe_finished",
                                model=model,
                                variant_index=variant_index,
                                prompt_index=index,
                                mode=mode,
                                completed=completed,
                                total=total,
                                attempt=attempt,
                            )
                        )
        win._handle_reasoning_progress(ReasoningProgress(kind="queue_done", completed=completed, total=total, reason=reason))


    def test_reasoning_table_widths_and_scroll_policy(self):
        win = self.ready_reasoning()
        self.start_without_worker(win)
        scroller = win._reasoning_variant_list.get_ancestor(Gtk.ScrolledWindow)
        self.assertEqual(scroller.get_policy(), (Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.ALWAYS))
        self.assertEqual(scroller.get_min_content_height(), 150)
        self.assertEqual(scroller.get_max_content_height(), 220)
        self.assertTrue(scroller.get_propagate_natural_height())
        for model, row in win._reasoning_model_rows.items():
            with self.subTest(model=model):
                grid = row.get_child()
                self.assertEqual(tuple(grid.get_child_at(column, 0).get_width_chars() for column in range(4)),
                                 (22, 20, 20, 13))
                for column in (1, 2):
                    cell = grid.get_child_at(column, 0)
                    self.assertIn("Acceptance:", cell.get_text())
                    self.assertIn("Finding:", cell.get_text())
                    self.assertTrue(cell.get_wrap())
                    self.assertEqual(cell.get_wrap_mode(), Pango.WrapMode.WORD_CHAR)
        win._queue_active = False

    def test_three_modes_restore_and_independent_limits(self):
        config = LastConfig(profile_id="a" * 32, test_type="reasoning", reasoning_max_tokens=8192,
                            reasoning_timeout_s=240, max_tokens=333, max_duration_s=420)
        win = self.ready_reasoning(config=config)
        self.assertEqual(win._test_type.get_selected(), 2)
        self.assertEqual(win._test_stack.get_visible_child_name(), "reasoning")
        self.assertEqual(win._start_button.get_label(), "Start reasoning check")
        self.assertEqual(win._reasoning_max_tokens_spin.get_value_as_int(), 8192)
        self.assertEqual(win._reasoning_timeout_spin.get_value_as_int(), 240)
        self.assertEqual(win._reasoning_sweep_check.get_label(), "Try multiple disabling parameters")
        self.assertTrue(win._reasoning_sweep_check.get_active())
        win._reasoning_max_tokens_spin.set_value(5000)
        win._reasoning_timeout_spin.set_value(200)
        saved = win._current_config()
        self.assertEqual((saved.max_tokens, saved.max_duration_s), (333, 420))
        self.assertEqual((saved.reasoning_max_tokens, saved.reasoning_timeout_s), (5000, 200))
        self.assertTrue(saved.reasoning_sweep)
        self.assertEqual(self.buffer_text(win._prompt_view.get_buffer()), "Hi")
        self.assertFalse(win._reasoning_prompts.get_expanded())
        self.assertEqual(win._reasoning_prompts.get_child().get_text(), "\n\n".join(PROMPTS))
        self.assertFalse(win._snapshots["reasoning"])

    def test_sweep_checkbox_restore_toggle_estimates_and_busy_state(self):
        config = LastConfig(profile_id="a" * 32, test_type="reasoning", reasoning_sweep=False)
        win = self.ready_reasoning(config=config)
        self.assertFalse(win._reasoning_sweep_check.get_active())
        self.assertFalse(win._current_config().reasoning_sweep)
        self.assertIn("2 testable of 2 selected · up to 12 requests", win._start_hint.get_text())
        with self.accessible_calls() as calls:
            win._reasoning_sweep_check.set_active(True)
        self.assertTrue(win._current_config().reasoning_sweep)
        self.assertIn("2 testable of 2 selected · up to 84 requests", win._start_hint.get_text())
        self.assertIn("2 testable of 2 selected · up to 84 requests",
                      self.accessible_value(calls, win._start_button, Gtk.AccessibleProperty.DESCRIPTION))
        with self.accessible_calls() as calls:
            win._reasoning_sweep_check.set_active(False)
        self.assertFalse(win._current_config().reasoning_sweep)
        self.assertIn("2 testable of 2 selected · up to 12 requests", win._start_hint.get_text())
        self.assertIn("2 testable of 2 selected · up to 12 requests",
                      self.accessible_value(calls, win._start_button, Gtk.AccessibleProperty.DESCRIPTION))
        win._reasoning_sweep_check.set_active(True)
        win._protocol_dropdown.set_selected(1)
        win._handle_models_ok([DiscoveredModel("model-a", ('{"mandatory":false,"supported_efforts":["none","high"]}',))],
                              win._discovery_scope())
        self.assertIn("1 testable of 1 selected · up to 12 requests", win._start_hint.get_text())
        win._reasoning_sweep_check.set_active(False)
        self.assertIn("1 testable of 1 selected · up to 6 requests", win._start_hint.get_text())
        for attr in ("_queue_active", "_replacement_pending"):
            setattr(win, attr, True)
            win._update_controls()
            self.assertFalse(win._reasoning_sweep_check.get_sensitive())
            setattr(win, attr, False)
        win._update_controls()
        self.assertTrue(win._reasoning_sweep_check.get_sensitive())
        win._reasoning_sweep_check.set_active(False)
        worker = self.start_without_worker(win)
        self.assertIs(worker.call_args.args[3].sweep, False)
        self.assertEqual(dict(win._snapshots["reasoning"].settings)["Requests planned"], 6)
        self.assertEqual(len(win._reasoning_variants["model-a"]), 1)

    def test_all_selected_models_testable_footer_accessibility_and_mode_separation(self):
        with self.accessible_calls() as calls:
            win = self.ready_reasoning()
            win._update_controls()
        self.assertTrue(win._start_button.get_sensitive())
        self.assertIn("2 testable of 2 selected · up to 84 requests", win._start_hint.get_text())
        self.assertNotIn("skipped", win._start_hint.get_text())
        description = self.accessible_value(calls, win._start_button, Gtk.AccessibleProperty.DESCRIPTION)
        self.assertIn("model-a, model-b", description)
        self.assertIn("0 selected blocked.", description)
        row = win._model_rows[0]
        self.assertEqual(row.reasoning_annotation.get_text(), "Unknown support — exploratory check")
        self.assertTrue(row.capability_button.get_sensitive())
        self.assertIn("Unknown support — exploratory check", self.accessible_value(calls, row, Gtk.AccessibleProperty.LABEL))
        self.assertTrue(win._reasoning_list.has_css_class(win._selection_class))
        win._test_type.set_selected(1)
        self.assertFalse(row.capability_button.get_visible())
        self.assertFalse(row.reasoning_annotation.get_visible())
        self.assertEqual(win._checked_models(), ["model-a", "model-b"])

    def test_catalog_annotations_show_advisory_support_and_sources(self):
        win = self.ready_reasoning(claims={
            "gpt-5.1": ('{"mandatory":true}',),
            "gpt-5.2": (),
        })
        self.assertEqual([row.reasoning_annotation.get_text() for row in win._model_rows],
                         ["Catalog: reasoning can be off", "Catalog: reasoning can be off"])
        self.assertIn("2 testable of 2 selected · up to 84 requests", win._start_hint.get_text())
        self.assertTrue(win._start_button.get_sensitive())
        win._open_capability("gpt-5.1")
        dialog = win._capability_dialog
        catalog = dialog.catalog_label.get_text()
        self.assertIn("Matched ID: gpt-5.1", catalog)
        self.assertIn("Support: Off can be requested", catalog)
        self.assertIn("Starting control: Documented catalog pair", catalog)
        self.assertIn("Conditions: Deprecated.", catalog)
        self.assertTrue(dialog.source_links)
        self.assertEqual(dialog.source_links[0].get_uri(), "https://developers.openai.com/api/docs/models/gpt-5.1.md")
        self.assertIn("Provider source 1", dialog.source_links[0].get_label())
        self.assertFalse(dialog.catalog_expander.get_expanded())
        dialog.catalog_expander.set_expanded(True)
        self.assertIsNotNone(self.find_label(dialog,
            "Support disagreement: Endpoint metadata does not advertise off capability"))
        self.assertEqual(self.buffer_text(dialog.off_view.get_buffer()), '{"reasoning_effort":"none"}')
        win._save_capability(dialog)
        self.assertIsNone(win._capability_dialog)
        self.assertEqual(win._model_rows[0].reasoning_annotation.get_text(), "Saved reasoning override")
        self.assertTrue(win._start_button.get_sensitive())
        worker = self.start_without_worker(win)
        self.assertEqual(len(worker.call_args.args[0]), 2)

    def test_mandatory_conflicting_and_unknown_models_remain_testable(self):
        win = self.ready_reasoning(claims={
            "model-a": ('{"mandatory":true}',),
            "model-b": ('{"mandatory":false}', '{"mandatory":true}'),
            "unknown": (),
        })
        self.assertTrue(win._start_button.get_sensitive())
        self.assertIsNone(win._start_requirement())
        self.assertEqual([row.reasoning_annotation.get_text() for row in win._model_rows],
                         ["Unknown support — exploratory check"] * 3)
        self.assertEqual({value.target.support for _, value in win._editable_reasoning(
            ["model-a", "model-b", "unknown"])}, {"unknown"})
        worker = self.start_without_worker(win)
        self.assertEqual(len(worker.call_args.args[0]), 3)

    def test_scope_changes_during_and_after_fetch_block_claims_and_start(self):
        win = self.ready_reasoning()
        old_scope = win._discovery_scope()
        win._fetching = True
        win._base_entry.set_text("https://changed.test/v1")
        win._handle_models_ok([DiscoveredModel("foreign", ('{"mandatory":false}',))], old_scope)
        self.assertFalse(win._fetching)
        self.assertEqual(win._models_status.get_text(), "Connection changed; fetch models again")
        self.assertNotIn("foreign", win._model_discovery)
        self.assertEqual(win._start_requirement(), "Fetch models for this endpoint and protocol before checking reasoning")
        self.assertFalse(win._model_rows[0].capability_button.get_sensitive())
        win._open_capability("model-a")
        self.assertIsNone(win._capability_dialog)
        win._base_entry.set_text("https://first.test/v1")
        self.assertIsNone(win._start_requirement())
        win._protocol_dropdown.set_selected(1)
        self.assertIn("Fetch models", win._start_requirement())
        win._handle_models_ok([DiscoveredModel("model-a", ('{"mandatory":false}',))], win._discovery_scope())
        self.assertIsNone(win._start_requirement())

    def test_capability_cancel_save_reset_and_exact_scope_preservation(self):
        win = self.ready_reasoning()
        win._open_capability("model-b")
        dialog = win._capability_dialog
        self.assertTrue(dialog.get_modal())
        self.assertIs(dialog.get_transient_for(), win)
        self.assertFalse(hasattr(dialog, "source_entry"))
        dialog.close()
        self.assertEqual(win._reasoning_overrides, ())
        win._open_capability("model-b")
        dialog = win._capability_dialog
        win._save_capability(dialog)
        self.assertIsNone(win._capability_dialog)
        self.assertEqual(len(win._reasoning_overrides), 1)
        target = dict(win._editable_reasoning(["model-b"]))["model-b"].target
        self.assertEqual(target.control_origin, "override")
        self.assertEqual(target.support, "unknown")
        other = ReasoningOverride("b" * 32, win._discovery_scope()[1], win._protocol_value(), "model-a", '{"reasoning":{"enabled":false}}', '{"reasoning":{"enabled":true}}')
        win._reasoning_overrides = (other,)
        win._save_capability(dialog) if win._capability_dialog else None
        win._open_capability("model-b")
        self.assertEqual(self.buffer_text(win._capability_dialog.on_view.get_buffer()), '{"reasoning_effort":"high"}')
        win._save_capability(win._capability_dialog, remove=True)
        self.assertEqual(win._reasoning_overrides, (other,))
        self.assertEqual(dict(win._editable_reasoning(["model-b"]))["model-b"].target.control_origin, "generic")

    def test_invalid_saved_controls_and_duplicates_require_explicit_repair(self):
        win = self.ready_reasoning()
        profile, scope, protocol = win._discovery_scope()
        invalid = ReasoningOverride(profile, scope, protocol, "model-a", "{}", "{}")
        win._reasoning_overrides = (invalid,)
        win._model_checkboxes[1].set_active(False)
        win._update_controls()
        self.assertFalse(win._start_button.get_sensitive())
        self.assertEqual(win._model_rows[0].reasoning_annotation.get_text(), "Invalid saved reasoning controls")
        self.assertEqual(win._model_rows[0].capability_button.get_label(), "Fix controls…")
        win._open_capability("model-a")
        dialog = win._capability_dialog
        self.assertEqual(dialog.preset_names[dialog.preset_dropdown.get_selected()], "Advanced JSON")
        self.assertEqual(self.buffer_text(dialog.off_view.get_buffer()), "{}")
        dialog.close()
        off, on = reasoning_preset_controls("Reasoning enabled", protocol=protocol)
        first = replace(invalid, off_json=off, on_json=on)
        second = replace(first, off_json='{"thinking":{"type":"disabled"}}', on_json='{"thinking":{"type":"enabled"}}')
        for duplicates in ((first, first), (first, second)):
            win._reasoning_overrides = duplicates
            win._update_controls()
            self.assertFalse(win._start_button.get_sensitive())
            self.assertEqual(win._model_rows[0].reasoning_annotation.get_text(), "Duplicate saved reasoning controls")
            self.assertEqual(win._model_rows[0].capability_button.get_label(), "Fix controls…")
        win._open_capability("model-a")
        dialog = win._capability_dialog
        self.assertIsNotNone(self.find_label(dialog, "This exact scope has duplicate saved controls and blocks testing. "
                                                    "Confirm Reset to automatic to remove them, or save one corrected control pair."))
        self.answer_reset(win, dialog, 1)
        self.assertEqual(win._reasoning_overrides, ())
        self.assertTrue(win._start_button.get_sensitive())
        self.assertEqual(dict(win._editable_reasoning(["model-a"]))["model-a"].target.control_origin, "metadata")
        win._handle_models_ok([DiscoveredModel("model-a", ('{"mandatory":true}',))], win._discovery_scope())
        self.assertEqual(win._model_rows[0].reasoning_annotation.get_text(), "Unknown support — exploratory check")
        self.assertTrue(win._start_button.get_sensitive())

    def test_save_reset_failure_and_scope_changes_cannot_activate_unsaved_controls(self):
        win = self.ready_reasoning()
        win._open_capability("model-a")
        dialog = win._capability_dialog
        win._save_capability(dialog)
        saved = win._reasoning_overrides
        self.assertEqual(len(saved), 1)
        win._open_capability("model-a")
        dialog = win._capability_dialog
        with mock.patch.object(window, "save_config", side_effect=OSError("remove failed")):
            self.answer_reset(win, dialog, 1)
        self.assertEqual(win._reasoning_overrides, saved)
        self.assertIs(win._capability_dialog, dialog)
        self.assertIn("remove failed", dialog.error_label.get_text())
        win._base_entry.set_text("https://other.test/v1")
        self.assertFalse(dialog.save_button.get_sensitive())
        self.assertFalse(dialog.remove_button.get_sensitive())
        win._save_capability(dialog, remove=True)
        self.assertEqual(win._reasoning_overrides, saved)
        dialog.close()
        win._base_entry.set_text("https://first.test/v1")
        win._handle_models_ok([DiscoveredModel("model-a"), DiscoveredModel("model-b")], win._discovery_scope())
        self.assertIsNotNone(dict(win._editable_reasoning(["model-a"]))["model-a"].target)
        win._reasoning_overrides = (replace(saved[0], off_json="{}", on_json="{}"),)
        win._model_checkboxes[0].set_active(True)
        win._model_checkboxes[1].set_active(False)
        win._update_controls()
        self.assertFalse(win._start_button.get_sensitive())
        win._open_capability("model-a")
        self.answer_reset(win, win._capability_dialog, 1)
        self.assertTrue(win._start_button.get_sensitive())

    def test_reasoning_uses_optional_key_fixed_prompts_and_existing_gate_priority(self):
        win = self.ready_reasoning(key=None)
        win._prompt_view.get_buffer().set_text("")
        with mock.patch.object(window, "detector_problem", return_value="Detector unavailable"):
            self.assertIsNone(win._start_requirement())
        win._keys_loaded = False
        win._fetching = True
        win._queue_active = True
        self.assertEqual(win._start_requirement(), CHECKING_KEYS)
        win._keys_loaded = True
        self.assertEqual(win._start_requirement(), FETCHING_MODELS)
        win._fetching = False
        self.assertEqual(win._start_requirement(), ACTIVE_QUEUE)
        win._queue_active = False
        win._base_entry.set_text("bad-url")
        self.assertEqual(win._start_requirement(), URL_ERROR)
        win._base_entry.set_text("https://first.test/v1")
        for box in win._model_checkboxes:
            box.set_active(False)
        self.assertEqual(win._start_requirement(), NO_MODELS)

    def test_worker_receives_exact_advanced_pair_without_mutating_other_results(self):
        win = self.ready_reasoning()
        win._open_capability("model-a")
        dialog = win._capability_dialog
        dialog.preset_dropdown.set_selected(dialog.preset_names.index("Advanced JSON"))
        off = '{"chat_template_kwargs":{"thinking":false}}'
        on = '{"chat_template_kwargs":{"thinking":true}}'
        dialog.off_view.get_buffer().set_text(off)
        dialog.on_view.get_buffer().set_text(on)
        win._save_capability(dialog)
        win._detection_results = [ModelDetection("old-detection", 1)]
        detections = win._detection_results
        win._capture_snapshot("fingerprints", "https://first.test/v1", ["old-detection"], (("Rounds", 1),))
        fingerprint_snapshot = win._snapshots["fingerprints"]
        worker = self.start_without_worker(win)
        target = worker.call_args.args[0][0]
        self.assertEqual((target.off_json, target.on_json), (off, on))
        self.complete(win)
        self.assertIs(win._detection_results, detections)
        self.assertIs(win._snapshots["fingerprints"], fingerprint_snapshot)
        win._setup_workflow("latency")
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        self.assertTrue(win._has_results("latency"))
        self.assertTrue(win._has_results("fingerprints"))
        self.assertTrue(win._has_results("reasoning"))
        self.assertEqual(win._reasoning_variants["model-a"][0], ReasoningVariant(off, on))
        self.assertEqual(len(win._reasoning_variants["model-a"]), 7)
        self.assertEqual(win._reasoning_rows[("model-a", 0)].summary.on_status, "Reasoning observed")

    def test_capability_validation_and_failed_save_roll_back_every_active_value(self):
        win = self.ready_reasoning()
        win._open_capability("model-a")
        dialog = win._capability_dialog
        self.assertEqual(dialog.efforts, ("minimal", "low", "medium", "high", "xhigh", "max"))
        dialog.preset_dropdown.set_selected(dialog.preset_names.index("Advanced JSON"))
        dialog.off_view.get_buffer().set_text('{"reasoning":{"effort":"low"}}')
        dialog.on_view.get_buffer().set_text('{"reasoning":{"effort":"high"}}')
        before = win._reasoning_overrides
        previous_config = win._last_config
        win._save_capability(dialog)
        self.assertTrue(dialog.error_label.get_text())
        self.assertEqual(win._reasoning_overrides, before)
        dialog.off_view.get_buffer().set_text('{"note":"reasoning-test-key"}')
        win._save_capability(dialog)
        self.assertEqual(dialog.error_label.get_text(), "Do not include API keys in reasoning controls")
        self.assertEqual(win._reasoning_overrides, before)
        off = '{"reasoning":{"effort":"none"}}'
        on = '{"reasoning":{"effort":"high"}}'
        dialog.off_view.get_buffer().set_text(off)
        dialog.on_view.get_buffer().set_text(on)
        with mock.patch.object(window, "save_config", side_effect=OSError("disk full")):
            win._save_capability(dialog)
        self.assertIs(win._capability_dialog, dialog)
        self.assertIn("disk full", dialog.error_label.get_text())
        self.assertEqual(win._reasoning_overrides, before)
        self.assertIs(win._last_config, previous_config)
        self.assertEqual(self.buffer_text(dialog.on_view.get_buffer()), on)
        win._save_capability(dialog)
        self.assertIsNone(win._capability_dialog)
        self.assertEqual((win._reasoning_overrides[0].off_json, win._reasoning_overrides[0].on_json), (off, on))

    def test_presets_protocol_choices_and_busy_editor_guards(self):
        win = self.ready_reasoning()
        win._open_capability("model-a")
        dialog = win._capability_dialog
        for preset in dialog.preset_names:
            dialog.preset_dropdown.set_selected(dialog.preset_names.index(preset))
            if preset != "Advanced JSON":
                self.assertEqual((self.buffer_text(dialog.off_view.get_buffer()), self.buffer_text(dialog.on_view.get_buffer())),
                                 reasoning_preset_controls(preset, protocol=win._protocol_value()))
        for attr in ("_fetching", "_replacement_pending", "_queue_active"):
            setattr(win, attr, True)
            win._update_controls()
            self.assertFalse(dialog.editors.get_sensitive())
            self.assertFalse(dialog.save_button.get_sensitive())
            win._save_capability(dialog)
            self.assertEqual(win._reasoning_overrides, ())
            setattr(win, attr, False)
        dialog.close()
        win._protocol_dropdown.set_selected(1)
        win._handle_models_ok([DiscoveredModel("model-a", ('{"mandatory":false}',))], win._discovery_scope())
        win._open_capability("model-a")
        self.assertEqual(win._capability_dialog.preset_names,
                         ("OpenAI effort", "Reasoning effort", "Reasoning enabled", "Advanced JSON"))
        win._capability_dialog.close()

    def test_frozen_redacted_provenance_worker_config_and_details(self):
        key = "reasoning-test-key"
        win = self.ready_reasoning()
        win._name_entry.set_text("Profile " + key)
        win._open_capability("model-a")
        win._save_capability(win._capability_dialog)
        override = win._reasoning_overrides[0]
        self.assertEqual(override.off_json, '{"reasoning":{"effort":"none"}}')
        win._reasoning_max_tokens_spin.set_value(8192)
        win._reasoning_timeout_spin.set_value(180)
        worker = self.start_without_worker(win)
        targets, _, actual_key, config = worker.call_args.args
        self.assertEqual(actual_key, key)
        self.assertEqual((config.max_tokens, config.timeout_s, config.sweep), (8192, 180, True))
        self.assertEqual(len(targets), 2)
        variants = win._reasoning_variants["model-a"]
        self.assertIsInstance(variants, tuple)
        self.assertEqual(len(variants), 7)
        with self.assertRaises(FrozenInstanceError):
            variants[0].off_json = "{}"
        snapshot = win._snapshots["reasoning"]
        settings = dict(snapshot.settings)
        self.assertNotIn(key, repr(snapshot))
        self.assertNotIn(key, repr(win._reasoning_eligibility))
        self.assertNotIn(key, repr(win._reasoning_variants))
        self.assertIs(settings["Parameter sweep"], True)
        self.assertEqual(settings["Requests planned"], 84)
        self.assertEqual(settings["model-a Control variants"], 7)
        self.assertEqual(settings["model-a Starting control"], "override")
        self.assertEqual(settings["model-a Catalog support"], "unknown")
        self.assertEqual(settings["model-a Catalog revision"], CATALOG_REVISION)
        self.assertEqual(settings["model-a variant 1 off JSON"], '{"reasoning":{"effort":"none"}}')
        self.assertIn("model-b Control variants", settings)
        win._handle_reasoning_progress(ReasoningProgress(kind="probe_started", model="model-a", prompt_index=1, mode="off", completed=0, total=84, variant_index=0))
        self.assertIn("variant 1 of 7", win._reasoning_status.get_text())
        self.assertEqual(win._waiting_states["reasoning"]["model-a"], "Running variant 1 of 7 · prompt 1 · off")
        win._handle_reasoning_progress(ReasoningProgress(kind="probe_finished", model="model-a", prompt_index=1, mode="off", completed=1, total=84,
            attempt=ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="off",
                                     result=self.evidence(tokens=None, content=key, reasoning="", error=key)),
            variant_index=0))
        text = win._reasoning_detail_label.get_text()
        self.assertIn("Reasoning-token count: Unavailable", text)
        self.assertIn("Prompt 3 · on", text)
        self.assertIn("Not run", text)
        self.assertNotIn(key, text)
        technical = win._reasoning_technical_label.get_text()
        self.assertIn("Catalog revision:", technical)
        self.assertIn("Starting control: override", technical)
        self.assertNotIn(key, technical)
        win._handle_reasoning_progress(ReasoningProgress(kind="queue_done", completed=1, total=84, reason="stopped"))
        win._open_capability("model-a")
        dialog = win._capability_dialog
        dialog.preset_dropdown.set_selected(dialog.preset_names.index("Reasoning enabled"))
        win._save_capability(dialog)
        win._reasoning_sweep_check.set_active(False)
        win._model_checkboxes[0].set_active(False)
        win._protocol_dropdown.set_selected(1)
        win._profile_dropdown.set_selected(1)
        win._test_type.set_selected(1)
        win._reasoning_overrides = ()
        win._model_discovery = {}
        win._reasoning_max_tokens_spin.set_value(1)
        win._render_reasoning_detail("model-a", 0)
        self.assertIs(win._snapshots["reasoning"], snapshot)
        self.assertEqual(dict(win._snapshots["reasoning"].settings), settings)
        self.assertIs(win._reasoning_variants["model-a"], variants)
        self.assertEqual(list(win._reasoning_rows), [("model-a", index) for index in range(7)])
        self.assertIn('Reasoning effort (reasoning.effort): off "none" → on "high"',
                      win._reasoning_rows[("model-a", 0)].get_child().get_child_at(0, 0).get_text())
        self.assertIn("Starting control: override", win._reasoning_technical_label.get_text())
        self.assertEqual(win._progress.get_fraction(), 0)
        win2 = self.ready_reasoning(claims={f"model-{key}": ('{"mandatory":false,"supported_efforts":["none","high"]}',)}, key=key)
        self.start_without_worker(win2)
        self.assertIn("model-[redacted]", win2._reasoning_variants)
        self.assertNotIn(key, repr(win2._reasoning_variants))
        self.assertIn(("model-[redacted]", 0), win2._reasoning_rows)
        win2.destroy()

    def test_findings_counts_all_slots(self):
        win = self.ready_reasoning()
        self.start_without_worker(win)
        self.complete(win, off=0, on=0)
        summary = win._reasoning_rows[("model-a", 0)].summary
        self.assertEqual((summary.off_acceptance, summary.on_acceptance), ("Accepted", "Accepted"))
        self.assertEqual((summary.off_status, summary.on_status), ("Off observed", "Enabled reasoning not observed"))
        self.assertEqual((summary.attempted, summary.resolved), (6, 6))
        self.assertIn("Adaptive reasoning or provider reporting may explain this", win._reasoning_interpretation.get_text())
        detail = win._reasoning_detail_label.get_text()
        self.assertTrue(win._reasoning_control_heading.get_text().startswith("Configured control · "))
        self.assertIn("Off acceptance: Accepted", detail)
        self.assertIn("Acceptance: Accepted", detail)
        self.assertIn("Reasoning-token count: 0", detail)
        self.assertIn("zero: 3", detail)
        self.assertIn("84 of 84 checks resolved · 84 requests sent · 0 checks skipped", win._reasoning_progress_count.get_text())
        self.assertEqual(win._waiting_states["reasoning"]["model-b"], "Finished · 42 of 42 requests sent.")
        self.assertEqual(win._waiting_states["reasoning"]["model-a"], "Finished · 42 of 42 requests sent.")
        self.assertEqual(win._reasoning_status.get_text(),
                         "Finished. Select a model to review its controls and reported evidence. 84 of 84 requests sent.")
        self.assertFalse(win._queue_disclosures["reasoning"].get_expanded())
        self.assertFalse(win._reasoning_technical.get_expanded())
        self.assertEqual(win._reasoning_content_stack.get_visible_child_name(), "content")

    def test_stop_error_and_auth_failure_retention(self):
        for terminal in ("stopped", "error", "completed-with-auth-error"):
            with self.subTest(terminal=terminal):
                win = self.ready_reasoning()
                self.start_without_worker(win)
                result = (self.evidence(tokens=8) if terminal != "completed-with-auth-error"
                          else self.evidence(status="http_error", http=401, tokens=None,
                                             content="", complete=False, error="Invalid API key."))
                attempt = ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="off", result=result)
                win._handle_reasoning_progress(ReasoningProgress(kind="probe_finished", model="model-a", prompt_index=1, mode="off", completed=1, total=84, attempt=attempt, variant_index=0))
                if terminal == "stopped":
                    old_speed_status = win._run_status.get_text()
                    win._on_stop(win._stop_button)
                    self.assertTrue(win._stop_event.is_set())
                    self.assertEqual(win._run_status.get_text(), old_speed_status)
                    self.assertIn("Stopping", win._reasoning_status.get_text())
                    win._handle_reasoning_progress(ReasoningProgress(kind="queue_done", completed=1, total=84, reason="stopped"))
                elif terminal == "error":
                    win._events.put(("reasoning_error", "worker failed"))
                    win._drain_events()
                else:
                    win._connection_expander.set_expanded(False)
                    win._handle_reasoning_progress(ReasoningProgress(kind="queue_done", completed=1, total=84, reason="completed"))
                self.assertFalse(win._queue_active)
                self.assertEqual(len(win._reasoning_attempts), 1)
                expected_off = "Inconclusive" if terminal == "completed-with-auth-error" else "Reasoning observed despite off"
                self.assertEqual(win._reasoning_rows[("model-a", 0)].summary.off_status, expected_off)
                self.assertEqual(win._reasoning_rows[("model-a", 0)].summary.on_status, "Inconclusive")
                unrun = win._reasoning_rows[("model-a", 1)].summary
                self.assertEqual((unrun.off_acceptance, unrun.off_status, unrun.attempted), ("Unknown", "Inconclusive", 0))
                if terminal == "completed-with-auth-error":
                    self.assertIn("Finished with request errors. Later controls were still tested.",
                                  win._reasoning_status.get_text())
                    self.assertFalse(win._connection_expander.get_expanded())
                win.destroy()
        win = self.ready_reasoning()
        with mock.patch.object(window, "run_reasoning_queue", side_effect=RuntimeError("echo secret-value")):
            win._run_reasoning_worker((), "https://first.test/v1", "secret-value", window.ReasoningConfig())
        events = []
        while not win._events.empty():
            events.append(win._events.get_nowait())
        self.assertIn(("reasoning_error", "echo [redacted]"), events)
        self.assertIn(("reasoning_exit", win._queue_generation), events)

    def test_stale_worker_exit_cannot_clear_a_newer_queue(self):
        win = self.ready_reasoning()
        win._queue_active = True
        stale = win._queue_generation
        win._queue_generation += 1
        win._events.put(("reasoning_exit", stale))
        win._events.put(("queue_exit", stale))
        win._drain_events()
        self.assertTrue(win._queue_active)
        win._events.put(("reasoning_exit", win._queue_generation))
        win._drain_events()
        self.assertFalse(win._queue_active)

    def test_rejected_unknown_unrun_and_zero_remain_distinct(self):
        win = self.ready_reasoning()
        self.start_without_worker(win)
        attempts = [
            ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="off",
                             result=self.evidence(status="http_error", http=400, tokens=None)),
        ]
        attempts += [ReasoningAttempt(model="model-a", variant_index=0, prompt_index=index, mode="on",
                                      result=self.evidence(tokens=None)) for index in range(1, 4)]
        attempts += [ReasoningAttempt(model="model-a", variant_index=1, prompt_index=index, mode=mode,
                                      result=self.evidence(tokens=0 if mode == "off" else 8))
                     for index in range(1, 4) for mode in ("off", "on")]
        attempts += [
            ReasoningAttempt(model="model-a", variant_index=2, prompt_index=1, mode="off", result=self.evidence(tokens=0)),
            ReasoningAttempt(model="model-a", variant_index=2, prompt_index=2, mode="off",
                             result=self.evidence(status="http_error", http=400, tokens=None)),
        ]
        attempts += [ReasoningAttempt(model="model-a", variant_index=2, prompt_index=index, mode="on",
                                      result=self.evidence(tokens=None)) for index in range(1, 4)]
        for variant_index in range(3, 7):
            attempts += [ReasoningAttempt(model="model-a", variant_index=variant_index, prompt_index=index, mode=mode,
                                          result=self.evidence(tokens=0 if mode == "off" else 8))
                         for index in range(1, 4) for mode in ("off", "on")]
        for index, attempt in enumerate(attempts, 1):
            win._handle_reasoning_progress(
                ReasoningProgress(kind="probe_finished", model="model-a", prompt_index=attempt.prompt_index, mode=attempt.mode, completed=index, total=42,
                                  attempt=attempt, variant_index=attempt.variant_index)
            )
        win._handle_reasoning_progress(ReasoningProgress(kind="queue_done", completed=39, total=42, reason="stopped"))
        summary0 = win._reasoning_rows[("model-a", 0)].summary
        self.assertEqual((summary0.off_acceptance, summary0.off_status, summary0.on_acceptance, summary0.on_status),
                         ("Rejected", "Request rejected", "Accepted", "Inconclusive"))
        self.assertEqual((summary0.attempted, summary0.resolved), (4, 4))
        summary1 = win._reasoning_rows[("model-a", 1)].summary
        self.assertEqual((summary1.off_acceptance, summary1.off_status, summary1.on_status),
                         ("Accepted", "Off observed", "Reasoning observed"))
        summary2 = win._reasoning_rows[("model-a", 2)].summary
        self.assertEqual((summary2.off_acceptance, summary2.off_status, summary2.attempted, summary2.resolved),
                         ("Mixed", "Request rejected", 5, 5))
        self.assertIn("39 requests sent · 0 checks skipped", win._reasoning_progress_count.get_text())
        self.assertTrue(win._waiting_states["reasoning"]["model-a"].startswith("Stopped"))
        win._reasoning_variant_list.select_row(win._reasoning_rows[("model-a", 0)])
        self.assertIn("accepted: 0 · rejected: 1 · unknown: 0 · skipped: 0 · not run: 2",
                      win._reasoning_detail_label.get_text())
        self.assertIn("Off evidence: observed: 0 · zero: 0 · unknown: 1 · skipped: 0 · not run: 2",
                      win._reasoning_detail_label.get_text())
        self.assertIn("Prompt 2 · off", win._reasoning_detail_label.get_text())
        self.assertIn("Not run", win._reasoning_detail_label.get_text())
        win._reasoning_variant_list.select_row(win._reasoning_rows[("model-a", 2)])
        self.assertIn("Off acceptance: Mixed", win._reasoning_detail_label.get_text())
        self.assertIn("accepted: 1 · rejected: 1 · unknown: 0 · skipped: 0 · not run: 1",
                      win._reasoning_detail_label.get_text())
        self.assertIn("Off evidence: observed: 0 · zero: 1 · unknown: 1 · skipped: 0 · not run: 1",
                      win._reasoning_detail_label.get_text())

    def test_replacement_cancel_and_replace_preserve_other_workflows(self):
        win = self.ready_reasoning()
        self.start_without_worker(win)
        self.complete(win)
        snapshot = win._snapshots["reasoning"]
        attempts = list(win._reasoning_attempts)
        variants = win._reasoning_variants
        row_keys = list(win._reasoning_rows)
        speed = RunRecord("model-a", 1, stream_result())
        win._records = [speed]
        win._capture_snapshot("latency", "https://first.test/v1", ["model-a"], (("Prompt", "Hi"),))
        speed_snapshot = win._snapshots["latency"]
        win._reasoning_sweep_check.set_active(False)
        dialog = self.open_replacement(win)
        self.assertEqual(dialog.heading.get_text(), "Replace the reasoning results from this session?")
        self.assertEqual(dialog.warning.get_text(), "Starting another reasoning check clears these results. They cannot be recovered.")
        self.assertIs(dialog.get_default_widget(), dialog.cancel_button)
        self.assertTrue(win._replacement_pending)
        self.answer_replacement(dialog, False)
        self.assertEqual(win._reasoning_attempts, attempts)
        self.assertIs(win._snapshots["reasoning"], snapshot)
        self.assertIs(win._reasoning_variants, variants)
        self.assertEqual(list(win._reasoning_rows), row_keys)
        dialog = self.open_replacement(win)
        self.answer_replacement(dialog, True)
        self.assertEqual(win._reasoning_attempts, [])
        self.assertIsNot(win._snapshots["reasoning"], snapshot)
        self.assertEqual(dict(win._snapshots["reasoning"].settings)["Requests planned"], 12)
        self.assertEqual(list(win._reasoning_rows), [("model-a", 0)])
        self.assertEqual(win._records, [speed])
        self.assertIs(win._snapshots["latency"], speed_snapshot)
        win._handle_reasoning_progress(ReasoningProgress(kind="queue_done", total=12, reason="stopped"))
        self.assertTrue(win._has_results("reasoning"))
        dialog = self.open_replacement(win)
        self.assertIsNotNone(dialog)
        dialog.cancel_button.emit("clicked")

    def test_two_variant_rows_isolation_selection_and_accessibility(self):
        win = self.ready_reasoning()
        win._model_checkboxes[1].set_active(False)
        paned = win._result_panes_by_mode["reasoning"]
        header = self.find_widget(win._reasoning_variants_expander.get_child(),
            lambda widget: isinstance(widget, Gtk.Grid) and widget.get_child_at(0, 0) is not None)
        self.assertEqual([header.get_child_at(column, 0).get_text() for column in range(4)],
                         ["Control", "Off", "On", "Requests sent"])
        self.start_without_worker(win)
        variants = win._reasoning_variants["model-a"]
        self.assertEqual(list(win._reasoning_rows), [("model-a", index) for index in range(len(variants))])
        for index, variant in enumerate(variants):
            row = win._reasoning_rows[("model-a", index)]
            origin = "Configured control" if index == 0 else f"Exploratory control {index}"
            self.assertTrue(row.get_child().get_child_at(0, 0).get_text().startswith(origin + " · "))
            for column, width in enumerate(window.REASONING_VARIANT_WIDTHS):
                cell = row.get_child().get_child_at(column, 0)
                self.assertEqual(cell.get_width_chars(), width)
                self.assertEqual(cell.get_width_chars(), header.get_child_at(column, 0).get_width_chars())
                self.assertFalse(cell.get_selectable())
        self.assertFalse(win._reasoning_technical.get_expanded())
        win._reasoning_variant_list.select_row(win._reasoning_rows[("model-a", 4)])
        self.assertEqual(win._selected_reasoning_variant, ("model-a", 4))
        win._handle_reasoning_progress(ReasoningProgress(kind="probe_started", model="model-a", prompt_index=1, mode="off", completed=0, total=42, variant_index=0))
        self.assertIn("model-a · variant 1 of 7 · prompt 1 · off", win._reasoning_status.get_text())
        for index in range(1, 4):
            for mode in ("off", "on"):
                completed = (index - 1) * 2 + (1 if mode == "off" else 2)
                attempt = ReasoningAttempt(
                    model="model-a", variant_index=0, prompt_index=index, mode=mode,
                    result=self.evidence(tokens=8, content=f"V0_{mode}_{index}", reasoning="V0_REASON"),
                )
                win._handle_reasoning_progress(
                    ReasoningProgress(kind="probe_finished", model="model-a", prompt_index=index, mode=mode, completed=completed, total=42, attempt=attempt, variant_index=0)
                )
        v1_attempts = [
            ReasoningAttempt(model="model-a", variant_index=1, prompt_index=1, mode="off",
                             result=self.evidence(status="http_error", http=400, tokens=None, error="V1_ERR")),
        ]
        for offset, attempt in enumerate(v1_attempts, 7):
            win._handle_reasoning_progress(
                ReasoningProgress(kind="probe_finished", model="model-a", prompt_index=attempt.prompt_index, mode=attempt.mode, completed=offset, total=42,
                                  attempt=attempt, variant_index=1)
            )
        self.assertEqual(win._selected_reasoning_variant, ("model-a", 4))
        self.assertIs(win._reasoning_variant_list.get_selected_row(), win._reasoning_rows[("model-a", 4)])
        detail_4 = win._reasoning_detail_label.get_text()
        self.assertTrue(win._reasoning_control_heading.get_text().startswith("Exploratory control 4 · "))
        self.assertNotIn("Off JSON:", detail_4)
        self.assertNotIn("On JSON:", detail_4)
        self.assertIn("Not run", detail_4)
        self.assertNotIn("V0_off_1", detail_4)
        self.assertNotIn("V0_REASON", detail_4)
        self.assertNotIn("V1_ERR", detail_4)
        tech_4 = win._reasoning_technical_label.get_text()
        self.assertIn("Variant: Exploratory control 4", tech_4)
        self.assertIn("Starting control: metadata", tech_4)
        self.assertIn(f"Off JSON: {variants[4].off_json}", tech_4)
        self.assertIn(f"On JSON: {variants[4].on_json}", tech_4)
        with self.accessible_calls() as calls:
            for index in range(1, 4):
                for mode, tokens in (("off", 0), ("on", 8)):
                    completed = 9 + (index - 1) * 2 + (1 if mode == "off" else 2)
                    attempt = ReasoningAttempt(
                        model="model-a", variant_index=4, prompt_index=index, mode=mode,
                        result=self.evidence(tokens=tokens, content=f"V4_{mode}_{index}", reasoning="V4_REASON" if tokens else ""),
                    )
                    win._handle_reasoning_progress(
                        ReasoningProgress(kind="probe_finished", model="model-a", prompt_index=index, mode=mode, completed=completed, total=42, attempt=attempt, variant_index=4)
                    )
        label_0 = self.accessible_value(calls, win._reasoning_rows[("model-a", 0)], Gtk.AccessibleProperty.LABEL)
        label_1 = self.accessible_value(calls, win._reasoning_rows[("model-a", 1)], Gtk.AccessibleProperty.LABEL)
        label_4 = self.accessible_value(calls, win._reasoning_rows[("model-a", 4)], Gtk.AccessibleProperty.LABEL)
        self.assertIn("Configured control", label_0)
        self.assertIn("Off acceptance: Accepted", label_0)
        self.assertIn("Off finding: Reasoning observed despite off", label_0)
        self.assertIn("6 of 6 requests sent", label_0)
        self.assertIn("Exploratory control", label_1)
        self.assertNotIn(variants[1].off_json, label_1)
        self.assertIn("Off acceptance: Rejected", label_1)
        self.assertIn("Off finding: Request rejected", label_1)
        self.assertIn("1 of 6 requests sent. Checks resolved: 1/6", label_1)
        self.assertIn("Exploratory control", label_4)
        self.assertNotIn(variants[4].off_json, label_4)
        self.assertIn("Off acceptance: Accepted", label_4)
        self.assertIn("Off finding: Off observed", label_4)
        self.assertIn("On finding: Reasoning observed", label_4)
        self.assertIn("6 of 6 requests sent. Checks resolved: 6/6", label_4)
        self.assertIn("V4_off_1", win._reasoning_detail_label.get_text())
        self.assertNotIn("V0_off_1", win._reasoning_detail_label.get_text())
        win._reasoning_variant_list.select_row(win._reasoning_rows[("model-a", 0)])
        self.assertIn("V0_off_1", win._reasoning_detail_label.get_text())
        self.assertNotIn("V4_off_1", win._reasoning_detail_label.get_text())

    def test_dynamic_per_model_variant_counts_in_footer_and_queue(self):
        win = self.ready_reasoning()
        win._open_capability("model-b")
        dialog = win._capability_dialog
        dialog.preset_dropdown.set_selected(dialog.preset_names.index("Advanced JSON"))
        dialog.off_view.get_buffer().set_text('{"reasoning":{"enabled":false}}')
        dialog.on_view.get_buffer().set_text('{"reasoning":{"enabled":true,"effort":"max"}}')
        win._save_capability(dialog)
        self.assertIn("2 testable of 2 selected · up to 90 requests", win._start_hint.get_text())
        win._reasoning_sweep_check.set_active(False)
        self.assertIn("2 testable of 2 selected · up to 12 requests", win._start_hint.get_text())
        win._reasoning_sweep_check.set_active(True)
        self.assertIn("2 testable of 2 selected · up to 90 requests", win._start_hint.get_text())
        self.start_without_worker(win)
        settings = dict(win._snapshots["reasoning"].settings)
        self.assertEqual(settings["Requests planned"], 90)
        self.assertEqual(settings["model-a Control variants"], 7)
        self.assertEqual(settings["model-b Control variants"], 8)
        self.assertEqual(len(win._reasoning_summaries), 15)
        completed = 0
        for variant_index in range(7):
            for prompt_index in range(1, 4):
                for mode, tokens in (("off", 0), ("on", 8)):
                    completed += 1
                    attempt = ReasoningAttempt(
                        model="model-a", variant_index=variant_index, prompt_index=prompt_index, mode=mode,
                        result=self.evidence(tokens=tokens),
                    )
                    win._handle_reasoning_progress(
                        ReasoningProgress(kind="probe_finished", model="model-a", prompt_index=prompt_index, mode=mode, completed=completed, total=90, attempt=attempt, variant_index=variant_index)
                    )
        win._handle_reasoning_progress(ReasoningProgress(kind="probe_started", model="model-b", prompt_index=1, mode="off", completed=completed, total=90, variant_index=7))
        self.assertIn("model-b · variant 8 of 8 · prompt 1 · off", win._reasoning_status.get_text())
        self.assertEqual(win._waiting_states["reasoning"]["model-b"], "Running variant 8 of 8 · prompt 1 · off")
        for prompt_index in range(1, 4):
            for mode, tokens in (("off", 0), ("on", 8)):
                completed += 1
                attempt = ReasoningAttempt(
                    model="model-b", variant_index=0, prompt_index=prompt_index, mode=mode,
                    result=self.evidence(tokens=tokens),
                )
                win._handle_reasoning_progress(
                    ReasoningProgress(kind="probe_finished", model="model-b", prompt_index=prompt_index, mode=mode, completed=completed, total=90, attempt=attempt, variant_index=0)
                )
        win._handle_reasoning_progress(ReasoningProgress(kind="queue_done", completed=48, total=90, reason="stopped"))
        self.assertEqual(win._waiting_states["reasoning"]["model-a"], "Finished · 42 of 42 requests sent.")
        self.assertEqual(win._waiting_states["reasoning"]["model-b"], "Stopped · 6 of 48 requests sent.")
        self.assertEqual(win._reasoning_summaries[("model-a", 6)].attempted, 6)
        win._reasoning_list.select_row(win._reasoning_model_rows["model-b"])
        self.assertEqual(win._reasoning_rows[("model-b", 0)].get_child().get_child_at(3, 0).get_text(), "6/6")
        self.assertEqual(win._reasoning_rows[("model-b", 7)].get_child().get_child_at(3, 0).get_text(), "0/6")

    def test_result_actions_and_shortcuts_select_exact_mode(self):
        win = self.ready_reasoning()
        self.start_without_worker(win)
        self.complete(win)
        snapshot = win._snapshots["reasoning"]
        win._activate_result_shortcut("models")
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        self.assertEqual(win._test_type_value(), "reasoning")
        win._stack.set_visible_child_name("reasoning")
        with mock.patch.object(win, "_on_start") as start:
            win._activate_result_shortcut("run")
            start.assert_called_once()
        self.assertIs(win._snapshots["reasoning"], snapshot)
        win._setup_workflow("fingerprints")
        self.assertEqual(win._test_type.get_selected(), 0)
        win._setup_workflow("latency")
        self.assertEqual(win._test_type.get_selected(), 1)
        win._setup_workflow("reasoning")
        self.assertEqual(win._test_type.get_selected(), 2)

    def loopback_reasoning(self, protocol, behavior, *, metadata=True, state=None):
        server, base_url = start_server(reasoning_behavior=behavior, reasoning_metadata=metadata)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        proxy = mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
        proxy.start()
        self.addCleanup(proxy.stop)
        if state is None:
            state = FakeState([Profile("c" * 32, "Reasoning loopback", base_url, protocol)],
                              LastConfig(profile_id="c" * 32, test_type="reasoning"))
        _app, win = self.patched_window(state)
        self.pump_until(lambda: win._keys_loaded, "reasoning saved keys")
        win._key_entry.set_text("test-key")
        win._fetch_button.emit("clicked")
        self.pump_until(lambda: win._models_fetched and not win._fetching, "reasoning model discovery")
        for box in win._model_checkboxes:
            box.set_active(True)
        return server, win, state

    def assert_loopback_result(self, server, win, protocol, behavior, *, sweep=True):
        expected = {
            "honor": ("Off observed", "Reasoning observed"),
            "ignore-off": ("Reasoning observed despite off", "Reasoning observed"),
            "ignore-on": ("Off observed", "Enabled reasoning not observed"),
            "no-usage": ("Inconclusive", "Inconclusive"),
        }
        cc_catalogue = (
            ({"reasoning_effort": "none"}, {"reasoning_effort": "high"}),
            ({"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "high"}}),
            ({"reasoning": {"enabled": False}}, {"reasoning": {"enabled": True}}),
            ({"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}),
            ({"enable_thinking": False}, {"enable_thinking": True}),
            ({"chat_template_kwargs": {"enable_thinking": False}}, {"chat_template_kwargs": {"enable_thinking": True}}),
            ({"chat_template_kwargs": {"thinking": False}}, {"chat_template_kwargs": {"thinking": True}}),
        )
        responses_pairs = (
            ({"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "high"}}),
            ({"reasoning": {"enabled": False}}, {"reasoning": {"enabled": True}}),
        )
        if protocol == RESPONSES:
            pairs_by_model = {"mock-fast": responses_pairs, "mock-slow": responses_pairs}
        elif sweep:
            pairs_by_model = {"mock-fast": (cc_catalogue[1], *cc_catalogue[:1], *cc_catalogue[2:]),
                              "mock-slow": cc_catalogue}
        else:
            pairs_by_model = {"mock-fast": (cc_catalogue[1],), "mock-slow": (cc_catalogue[0],)}
        models = ("mock-fast", "mock-slow")
        total_requests = sum(len(pairs) * len(PROMPTS) * 2 for pairs in pairs_by_model.values())
        dialect_keys = {"reasoning_effort", "reasoning", "thinking", "enable_thinking", "chat_template_kwargs"}
        win._start_button.emit("clicked")
        self.pump_until(lambda: not win._queue_active and len(win._reasoning_attempts) == total_requests,
                        f"{protocol} {behavior} reasoning completion")
        self.assertEqual(len(server.request_log), total_requests)
        self.assertEqual({body["model"] for body in server.request_log}, set(models))
        offset = 0
        for model in models:
            pairs = pairs_by_model[model]
            expected_requests = len(pairs) * len(PROMPTS) * 2
            bodies = server.request_log[offset:offset + expected_requests]
            offset += expected_requests
            for index, body in enumerate(bodies):
                variant_index, slot = divmod(index, len(PROMPTS) * 2)
                prompt_index, mode_index = divmod(slot, 2)
                controls = pairs[variant_index][mode_index]
                for field, value in controls.items():
                    self.assertEqual(body[field], value)
                self.assertTrue((dialect_keys - set(controls)).isdisjoint(body))
                self.assertEqual(body["max_completion_tokens" if protocol == CHAT_COMPLETIONS else "max_output_tokens"], 4096)
                self.assertNotIn("max_tokens", body)
                self.assertTrue(body["stream"])
                if protocol == CHAT_COMPLETIONS:
                    self.assertEqual(body["messages"], [{"role": "user", "content": PROMPTS[prompt_index]}])
                    self.assertEqual(body["stream_options"], {"include_usage": True})
                else:
                    self.assertEqual(body["input"], PROMPTS[prompt_index])
        for model in models:
            pairs = pairs_by_model[model]
            self.assertEqual(win._reasoning_variants[model], tuple(
                ReasoningVariant(
                    off_json=json.dumps(off_fields, sort_keys=True, separators=(",", ":")),
                    on_json=json.dumps(on_fields, sort_keys=True, separators=(",", ":")),
                )
                for off_fields, on_fields in pairs
            ))
            for variant_index in range(len(pairs)):
                summary = win._reasoning_summaries[(model, variant_index)]
                self.assertEqual((summary.off_acceptance, summary.on_acceptance), ("Accepted", "Accepted"))
                self.assertEqual((summary.off_status, summary.on_status), expected[behavior])
                self.assertEqual((summary.attempted, summary.resolved), (6, 6))
        self.assertEqual(list(win._reasoning_rows),
                         [("mock-fast", index) for index in range(len(pairs_by_model["mock-fast"]))])
        win._reasoning_list.select_row(win._reasoning_model_rows["mock-slow"])
        self.assertEqual(list(win._reasoning_rows),
                         [("mock-slow", index) for index in range(len(pairs_by_model["mock-slow"]))])
        for model in models:
            count = len(pairs_by_model[model]) * len(PROMPTS) * 2
            self.assertEqual(win._waiting_states["reasoning"][model],
                             f"Finished · {count} of {count} requests sent.")
        self.assertNotIn("test-key", repr(win._snapshots["reasoning"]))
        self.assertNotIn("test-key", repr(win._reasoning_eligibility))
        self.assertNotIn("test-key", repr(win._reasoning_variants))
        self.assertNotIn("test-key", win._reasoning_detail_label.get_text())
        self.assertNotIn("test-key", win._reasoning_technical_label.get_text())

    def test_real_loopback_matrix_both_protocols_all_behaviors(self):
        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            for behavior in ("honor", "ignore-off", "ignore-on", "no-usage"):
                with self.subTest(protocol=protocol, behavior=behavior):
                    server, win, _state = self.loopback_reasoning(protocol, behavior)
                    self.assertEqual(win._checked_models(), ["mock-fast", "mock-slow"])
                    self.assertTrue(win._start_button.get_sensitive())
                    self.assert_loopback_result(server, win, protocol, behavior)
                    win.destroy()

    def test_real_loopback_single_control_mode_sends_twelve_requests(self):
        server, win, _state = self.loopback_reasoning(CHAT_COMPLETIONS, "honor")
        self.assertTrue(win._reasoning_sweep_check.get_active())
        self.assertIn("2 testable of 2 selected · up to 84 requests", win._start_hint.get_text())
        win._reasoning_sweep_check.set_active(False)
        self.assertIn("2 testable of 2 selected · up to 12 requests", win._start_hint.get_text())
        self.assert_loopback_result(server, win, CHAT_COMPLETIONS, "honor", sweep=False)
        win.destroy()

    def test_real_loopback_id_only_override_reopens_without_metadata(self):
        server, win, state = self.loopback_reasoning(CHAT_COMPLETIONS, "honor", metadata=False)
        self.assertTrue(win._start_button.get_sensitive())
        win._open_capability("mock-fast")
        dialog = win._capability_dialog
        dialog.preset_dropdown.set_selected(dialog.preset_names.index("Reasoning effort"))
        win._save_capability(dialog)
        self.assertTrue(win._start_button.get_sensitive())
        self.assertEqual(win._reasoning_overrides[0].model, "mock-fast")
        win._save_config()
        win.destroy()
        _app, reopened = self.make_window(state)
        self.pump_until(lambda: reopened._keys_loaded, "reopened saved keys")
        reopened._key_entry.set_text("test-key")
        reopened._fetch_button.emit("clicked")
        self.pump_until(lambda: reopened._models_fetched and not reopened._fetching, "ID-only rediscovery")
        self.assertEqual(reopened._model_discovery["mock-fast"].reasoning_claims, ())
        self.assertEqual(reopened._checked_models(), ["mock-fast", "mock-slow"])
        reopened_eligible = dict(reopened._editable_reasoning(["mock-fast"]))["mock-fast"]
        self.assertEqual(reopened_eligible.target.control_origin, "override")
        self.assertTrue(reopened._reasoning_sweep_check.get_active())
        reopened._open_capability("mock-fast")
        self.assertEqual(self.buffer_text(reopened._capability_dialog.off_view.get_buffer()),
                         '{"reasoning":{"effort":"none"}}')
        reopened._capability_dialog.close()
        self.assert_loopback_result(server, reopened, CHAT_COMPLETIONS, "honor")

@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ConnectionRefinementTests(UITestCase):
    def test_restoring_ready_profile_clears_fetch_focus_without_expanding(self):
        win = self.ready_window()
        win._fetch_focus_hint = True
        win._watch_models_adjustment()
        win._load_profile_fields(win._current_profile)
        self.assertFalse(win._connection_expander.get_expanded())
        self.assertFalse(win._fetch_focus_hint)
        self.assertEqual(win._models_adjust_handler, 0)

    def test_cancel_fetch_preserves_models_selection_and_test_stop(self):
        win = self.ready_window()
        scope = win._discovery_scope()
        win._handle_models_ok([DiscoveredModel("model-a"), DiscoveredModel("model-b")], scope)
        for checkbox in win._model_checkboxes:
            checkbox.set_active(True)
        win._search.set_text("model-a")
        win._apply_model_filter()
        discovery = win._model_discovery
        selected = win._checked_models()
        with mock.patch.object(window.threading, "Thread"):
            win._on_fetch(win._fetch_button)
        generation = win._fetch_generation
        self.assertTrue(win._cancel_fetch_button.get_visible())
        self.assertTrue(win._cancel_fetch_button.get_sensitive())
        self.assertFalse(win._stop_button.get_sensitive())
        win._fetch_focus_hint = True
        win._watch_models_adjustment()
        with mock.patch.object(win._fetch_button, "grab_focus") as focus, \
                mock.patch.object(win, "_announce_status") as announce:
            win._cancel_fetch_button.emit("clicked")
        message = "Model fetch cancelled. Existing models are unchanged."
        announce.assert_called_once_with(message)
        focus.assert_called_once()
        self.assertEqual(win._models_status.get_text(), message)
        self.assertEqual(win._fetch_generation, generation + 1)
        self.assertFalse(win._fetching)
        self.assertFalse(win._fetch_focus_hint)
        self.assertEqual(win._models_adjust_handler, 0)
        self.assertFalse(win._cancel_fetch_button.get_visible())
        self.assertTrue(win._fetch_button.get_sensitive())
        self.assertEqual(win._fetch_button.get_label(), "Fetch models")
        self.assertIs(win._model_discovery, discovery)
        self.assertEqual(win._models_scope, scope)
        self.assertEqual(win._checked_models(), selected)
        self.assertFalse(win._stop_event.is_set())
        for kind, value in (("models_ok", [DiscoveredModel("obsolete")]), ("models_error", "Obsolete failure")):
            win._events.put((kind, (generation, scope, value)))
        win._drain_events()
        self.assertEqual(win._models_status.get_text(), message)
        self.assertEqual(win._checked_models(), selected)
        win._cancel_fetch(win._cancel_fetch_button)
        self.assertEqual(win._fetch_generation, generation + 1)

    def test_same_scope_supersession_discards_stale_success_and_error(self):
        for outcome, current_value in (("models_ok", [DiscoveredModel("current")]), ("models_error", "Current failure")):
            with self.subTest(outcome=outcome):
                win = self.ready_window()
                selected = win._checked_models()
                scope = win._discovery_scope()
                with mock.patch.object(window.threading, "Thread") as thread:
                    win._on_fetch(win._fetch_button)
                    old_generation = win._fetch_generation
                    win._cancel_fetch(win._cancel_fetch_button)
                    win._on_fetch(win._fetch_button)
                current_generation = win._fetch_generation
                self.assertGreater(current_generation, old_generation)
                self.assertEqual(thread.call_args.kwargs["args"],
                                 (win._base_entry.get_text().rstrip("/"), win._effective_key(), scope, current_generation))
                status = win._models_status.get_text()
                for kind, value in (("models_ok", [DiscoveredModel("obsolete")]), ("models_error", "Obsolete failure")):
                    win._events.put((kind, (old_generation, scope, value)))
                win._drain_events()
                self.assertTrue(win._fetching)
                self.assertTrue(win._cancel_fetch_button.get_visible())
                self.assertEqual(win._models_status.get_text(), status)
                self.assertEqual(win._checked_models(), selected)
                self.assertNotIn("obsolete", win._model_discovery)
                win._events.put((outcome, (current_generation, scope, current_value)))
                win._drain_events()
                self.assertFalse(win._fetching)
                self.assertFalse(win._cancel_fetch_button.get_visible())
                if outcome == "models_ok":
                    self.assertEqual(win._checked_models(), ["current"])
                else:
                    self.assertEqual(win._models_status.get_text(), "Current failure")
                    self.assertEqual(win._checked_models(), selected)
                win.destroy()

    def test_changed_scope_error_does_not_become_new_connection_error(self):
        win = self.ready_window()
        selected = win._checked_models()
        with mock.patch.object(window.threading, "Thread"):
            win._on_fetch(win._fetch_button)
        scope = win._discovery_scope()
        win._base_entry.set_text("https://changed.test/v1")
        win._events.put(("models_error", (win._fetch_generation, scope, "Old endpoint rejected the key")))
        win._drain_events()
        self.assertEqual(win._models_status.get_text(), "Connection changed; fetch models again")
        self.assertEqual(win._connection_status.get_text(), "")
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertFalse(win._fetching)
        self.assertTrue(win._fetch_button.get_sensitive())
        self.assertEqual(win._checked_models(), selected)

    def test_fetch_worker_events_capture_generation_and_scope(self):
        with mock.patch.object(window.threading, "Thread"):
            win = self.ready_window()
        scope = win._discovery_scope()
        win._drain_events()
        for error in (None, RuntimeError("Discovery failed")):
            with self.subTest(error=error), mock.patch.object(window.httpx, "Client"), \
                    mock.patch.object(window, "fetch_models", return_value=[DiscoveredModel("discovered")], side_effect=error):
                win._fetch_worker(win._base_entry.get_text(), "dummy-key", scope, 17)
                kind, payload = win._events.get_nowait()
                self.assertEqual(kind, "models_error" if error else "models_ok")
                self.assertEqual(payload[:2], (17, scope))
                if error:
                    self.assertIn("Discovery failed", payload[2])
                else:
                    self.assertEqual(payload[2], [DiscoveredModel("discovered")])

    def test_close_veto_keeps_fetch_live_and_successful_close_invalidates_events(self):
        win = self.ready_window()
        with mock.patch.object(window.threading, "Thread"):
            win._on_fetch(win._fetch_button)
        generation = win._fetch_generation
        scope = win._discovery_scope()
        selected = win._checked_models()
        for failure in ("_commit_current_profile", "_save_config"):
            with self.subTest(failure=failure), mock.patch.object(win, "_commit_current_profile", return_value=failure != "_commit_current_profile"), \
                    mock.patch.object(win, "_save_config", return_value=failure != "_save_config"):
                self.assertTrue(win._on_close_request(win))
                self.assertEqual(win._fetch_generation, generation)
                self.assertTrue(win._fetching)
                self.assertFalse(win._stop_event.is_set())
        with mock.patch.object(win, "_commit_current_profile", return_value=True), \
                mock.patch.object(win, "_save_config", return_value=True):
            self.assertFalse(win._on_close_request(win))
        self.assertEqual(win._fetch_generation, generation + 1)
        self.assertFalse(win._fetching)
        self.assertTrue(win._stop_event.is_set())
        status = win._models_status.get_text()
        for kind, value in (("models_ok", [DiscoveredModel("after-close")]), ("models_error", "Late close failure")):
            win._events.put((kind, (generation, scope, value)))
        win._drain_events()
        self.assertEqual(win._models_status.get_text(), status)
        self.assertEqual(win._checked_models(), selected)
        self.assertNotIn("after-close", win._model_discovery)

    def test_only_successful_scoped_nonempty_fetch_compacts_connection(self):
        win = self.ready_window()
        win._connection_expander.set_expanded(True)
        scope = win._discovery_scope()
        win._handle_models_ok([DiscoveredModel("model-a")], scope)
        self.assertFalse(win._connection_expander.get_expanded())
        win._connection_expander.set_expanded(True)
        win._update_controls()
        self.assertTrue(win._connection_expander.get_expanded())
        win._connection_expander.set_expanded(False)
        win._handle_models_ok([], scope)
        self.assertTrue(win._connection_expander.get_expanded())
        win._connection_expander.set_expanded(False)
        win._handle_models_ok([DiscoveredModel("foreign")], (scope[0], "https://other.test/v1", scope[2]))
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertNotIn("foreign", win._model_discovery)

    def test_connection_summary_is_current_safe_and_manual_collapse_does_not_commit(self):
        win = self.ready_window(key="private-key")
        profile = win._current_profile
        win._name_entry.set_text("Edited private-key")
        win._base_entry.set_text("https://user:pass@edited.test/v2?token=secret#fragment")
        with mock.patch.object(win, "_commit_current_profile") as commit:
            win._connection_expander.set_expanded(False)
        commit.assert_not_called()
        self.assertIs(win._current_profile, profile)
        text = win._connection_summary.get_text()
        for value in ("https://edited.test/v2", "Chat Completions", win._key_status.get_text()):
            self.assertIn(value, text)
        for value in ("private-key", "user:pass", "token=secret", "#fragment"):
            self.assertNotIn(value, text)
        self.assertNotIn("Edited", text)
        self.assertEqual(win._connection_summary.get_tooltip_text(), text)
        win._queue_active = True
        win._update_controls()
        self.assertTrue(win._connection_expander.get_sensitive())
        self.assertFalse(win._base_entry.get_sensitive())
        win._queue_active = False

    def test_connection_recovery_invalidates_delayed_fetch_focus_and_scroll(self):
        win = self.ready_window()
        for recover in (
            lambda: win._connection_expander.set_expanded(True),
            lambda: win._set_connection_status("Check this connection"),
            lambda: win._handle_models_error("Network unavailable", win._discovery_scope()),
            lambda: win._handle_key_error("Key store unavailable"),
            lambda: win._base_entry.set_text("https://changed.test/v1"),
            lambda: win._protocol_dropdown.set_selected(1),
        ):
            with self.subTest(recover=recover):
                win._connection_expander.set_expanded(False)
                win._fetch_focus_hint = True
                win._watch_models_adjustment()
                recover()
                self.assertTrue(win._connection_expander.get_expanded())
                self.assertFalse(win._fetch_focus_hint)
                self.assertEqual(win._models_adjust_handler, 0)
                with mock.patch.object(win._model_checkboxes[0], "grab_focus") as focus, \
                        mock.patch.object(win, "_ensure_models_visible") as scroll:
                    win._reveal_models()
                    win._ensure_fetched_models_visible()
                focus.assert_not_called()
                scroll.assert_not_called()

    def test_requirement_expands_before_focusing_hidden_key(self):
        win = self.ready_window(mode="fingerprints", key=None)
        win._connection_expander.set_expanded(False)
        expanded = []
        with mock.patch.object(win._key_entry, "grab_focus", side_effect=lambda: expanded.append(win._connection_expander.get_expanded())):
            win._focus_requirement()
        self.assertEqual(expanded, [True])

    def test_compact_scroll_preserves_fitting_first_row_but_aligns_clipped_rows(self):
        win = self.ready_window()
        win._connection_expander.set_expanded(False)
        adjustment = mock.Mock()
        adjustment.get_lower.return_value = 0
        adjustment.get_value.return_value = 40
        adjustment.get_page_size.return_value = 200
        adjustment.get_upper.return_value = 600
        section = mock.Mock()
        section.get_y.return_value = 20
        row = mock.Mock()
        row.get_y.return_value = 80
        row.get_height.return_value = 40
        with mock.patch.object(win._setup_scroller, "get_vadjustment", return_value=adjustment), \
                mock.patch.object(win._models_section, "compute_bounds", return_value=(True, section)), \
                mock.patch.object(win._model_rows[0], "compute_bounds", return_value=(True, row)):
            win._ensure_models_visible()
            adjustment.set_value.assert_not_called()
            row.get_y.return_value = 190
            win._ensure_models_visible()
            adjustment.set_value.assert_called_once_with(52)
            adjustment.set_value.reset_mock()
            section.get_y.return_value = -20
            row.get_y.return_value = 80
            win._ensure_models_visible()
            adjustment.set_value.assert_called_once_with(12)


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class FingerprintFindingTests(UITestCase):
    def test_selected_finding_names_candidate_and_calibration_without_repetition(self):
        win = self.ready_window(mode="fingerprints")
        self.assertFalse(win._fp_finding_box.get_visible())
        self.render_detection(win, parsed())
        self.assertEqual(win._fp_finding_heading.get_text(), "selected-model — Top library candidate: Bank-First")
        self.assertEqual(win._fp_finding_probability.get_text(), "Probability within the fingerprint library: 75%")
        self.assertFalse(win._fp_calibration_expander.get_expanded())
        self.assertTrue(win._fp_finding_box.get_visible())
        self.assertTrue(win._fp_interpretation.get_focusable())
        self.assertNotIn("Bank-First", win._fp_interpretation.get_text())
        self.assertNotIn("75%", win._fp_interpretation.get_text())
        self.assertEqual(win._evidence_label(parsed()), "Round 1 complete")
        complete = parsed([scored_round(1), scored_round(2)])
        self.assertNotIn("requested rounds produced", win._detection_interpretation(complete))
        self.assertIs(win._fp_finding_box.get_next_sibling(), win._fp_failures)
        self.assertIn(win._result_panes_by_mode["fingerprints"], self.ancestors(win._fp_interpretation))
        win._on_detection_selected(win._fp_list, None)
        self.assertFalse(win._fp_finding_box.get_visible())

    def test_unusable_and_incomplete_rankings_never_leak_raw_probability(self):
        win = self.ready_window(mode="fingerprints")
        partial = scored_round(label="Partial sample ranking")
        partial["analysis"]["used_outputs"] = 1
        for result, heading in (
            (parsed([partial]), "Top library candidate: Bank-First"),
            (parsed([scored_round(label="Uncalibrated ranking")]), "Top library candidate: Bank-First"),
            (parsed([scored_round(label="Not like a language model reply")]), "No usable identity evidence"),
            (parsed([]), "No candidate ranking"),
        ):
            with self.subTest(status=result.evidence_status):
                self.render_detection(win, result)
                self.assertEqual(win._fp_finding_heading.get_text(), "selected-model — " + heading)
                self.assertEqual(win._fp_finding_probability.get_text(), "Probability within the fingerprint library: Unavailable")
                self.assertNotIn("%", win._fp_interpretation.get_text())
                if result.evidence_status == "No identified reply":
                    self.assertNotIn("Bank-First", win._fp_finding_heading.get_text())


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class BeginnerReasoningTests(UITestCase):
    ready_reasoning = ReasoningWorkflowTests.ready_reasoning
    start_without_worker = ReasoningWorkflowTests.start_without_worker
    evidence = staticmethod(ReasoningWorkflowTests.evidence)
    complete = ReasoningWorkflowTests.complete

    def test_controls_modal_previews_payload_and_live_validates(self):
        win = self.ready_reasoning(claims={"gpt-5.1": ()})
        win._open_capability("gpt-5.1")
        dialog = win._capability_dialog
        self.assertTrue(dialog.preview_label.get_visible())
        self.assertTrue(dialog.preview_label.get_selectable())
        self.assertTrue(dialog.preview_label.get_text().startswith("Off: {"))
        self.assertIn("On: {", dialog.preview_label.get_text())
        self.assertFalse(dialog.controls_expander.get_expanded())
        self.assertTrue(dialog.save_button.get_sensitive())
        valid_off = self.buffer_text(dialog.off_view.get_buffer())
        dialog.preset_dropdown.set_selected(dialog.preset_names.index("Advanced JSON"))
        dialog.off_view.get_buffer().set_text("invalid JSON")
        self.pump_until(lambda: not dialog.save_button.get_sensitive() and bool(dialog.error_label.get_text()),
                        "live JSON validation")
        self.assertTrue(dialog.error_label.has_css_class("error"))
        self.assertEqual(dialog.preview_label.get_text(), "Will not send: correct the JSON controls below.")
        win._update_controls()
        self.assertFalse(dialog.save_button.get_sensitive())
        dialog.off_view.get_buffer().set_text(valid_off)
        self.pump_until(dialog.save_button.get_sensitive, "valid controls becoming saveable")
        self.assertEqual(dialog.error_label.get_text(), "")
        self.assertFalse(dialog.error_label.has_css_class("error"))
        self.assertTrue(dialog.preview_label.get_text().startswith("Off: {"))
        self.assertIn("On: {", dialog.preview_label.get_text())
        win._queue_active = True
        win._update_controls()
        self.assertFalse(dialog.save_button.get_sensitive())
        win._queue_active = False
        win._update_controls()
        self.assertTrue(dialog.save_button.get_sensitive())
        dialog.cancel_button.emit("clicked")

    def test_capability_disclosures_associations_and_error_announcement(self):
        win = self.ready_reasoning()
        row = win._model_rows[1]
        self.assertEqual(row.capability_button.get_label(), "Controls…")
        with self.accessible_calls() as calls:
            win._open_capability("model-b")
        dialog = win._capability_dialog
        self.assertEqual(dialog.get_title(), "Reasoning controls: model-b")
        self.assertTrue(dialog.has_css_class(win._window_css_class))
        self.assertFalse(dialog.metadata_expander.get_expanded())
        self.assertFalse(dialog.controls_expander.get_expanded())
        self.assertEqual(dialog.eligibility_label.get_text(), "Unknown support — exploratory check")
        catalog = dialog.catalog_label.get_text()
        self.assertIn(f"Catalog revision: {CATALOG_REVISION}", catalog)
        self.assertIn("Matched ID: No exact match", catalog)
        self.assertIn("Support: Support is unknown", catalog)
        self.assertIn("Starting control: Exploratory protocol-valid pair", catalog)
        self.assertFalse(dialog.catalog_expander.get_expanded())
        self.assertIs(dialog.controls_expander.get_next_sibling(), dialog.catalog_expander)
        self.assertIs(dialog.get_default_widget(), dialog.cancel_button)
        self.assertEqual(dialog.cancel_button.get_parent().get_halign(), Gtk.Align.END)
        dialog.catalog_expander.set_expanded(True)
        self.assertIn("Catalog support is advisory, not a test result", self.find_label(
            dialog, "Catalog support is advisory, not a test result. Unknown or reasoning-only models "
                    "can still receive an exploratory check. Endpoint availability is separate.").get_text())
        self.assertFalse(hasattr(dialog, "source_entry"))
        self.assertEqual(dialog.off_view.get_editable(), False)
        for text, widget in (("Control preset", dialog.preset_dropdown),):
            label = self.find_label(dialog, text)
            self.assertIs(label.get_mnemonic_widget(), widget)
            self.assertTrue(label.get_use_underline())
            self.assertEqual(label.get_mnemonic_keyval(), ord("p"))
        for text, key, widget in (("Exact off JSON", "f", dialog.off_view), ("Exact on JSON", "n", dialog.on_view)):
            label = self.find_label(dialog.controls_expander.get_child(), text)
            self.assertIs(label.get_mnemonic_widget(), widget)
            self.assertTrue(label.get_use_underline())
            self.assertEqual(label.get_mnemonic_keyval(), ord(key))
        with mock.patch.object(dialog.off_view, "grab_focus") as focus:
            dialog.preset_dropdown.set_selected(dialog.preset_names.index("Advanced JSON"))
        focus.assert_called_once()
        self.assertTrue(dialog.controls_expander.get_expanded())
        self.assertTrue(dialog.off_view.get_editable())
        dialog.off_view.get_buffer().set_text("invalid JSON")
        self.assertFalse(dialog.save_button.get_sensitive())
        self.assertTrue(dialog.error_label.get_text())
        dialog.controls_expander.set_expanded(False)
        with mock.patch.object(win, "_announce_status") as announce, mock.patch.object(dialog.error_label, "grab_focus") as focus:
            win._save_capability(dialog)
        self.assertTrue(dialog.controls_expander.get_expanded())
        focus.assert_called_once()
        announce.assert_called_once_with(dialog.error_label.get_text())
        self.assertEqual(self.buffer_text(dialog.off_view.get_buffer()), "invalid JSON")
        self.assertEqual(win._reasoning_overrides, ())
        dialog.off_view.get_buffer().set_text('{"reasoning":{"enabled":false}}')
        dialog.on_view.get_buffer().set_text('{"reasoning":{"enabled":true}}')
        self.assertTrue(dialog.save_button.get_sensitive())
        win._save_capability(dialog)
        self.assertIsNone(win._capability_dialog)
        self.assertEqual(len(win._reasoning_overrides), 1)
        self.assertEqual(win._model_rows[1].reasoning_annotation.get_text(), "Saved reasoning override")
        self.assertTrue(row.capability_button.get_sensitive())

    def test_model_first_selection_preserves_exploration_and_isolates_evidence(self):
        claim = ('{"mandatory":false,"supported_efforts":["none","high"]}',)
        win = self.ready_reasoning(claims={"model-a": claim, "model-b": claim})
        self.start_without_worker(win)
        self.assertEqual(list(win._reasoning_model_rows), ["model-a", "model-b"])
        self.assertEqual(len(win._reasoning_summaries), 14)
        self.assertEqual(list(win._reasoning_rows), [("model-a", index) for index in range(7)])
        self.assertFalse(win._reasoning_variants_expander.get_expanded())
        win._reasoning_variant_list.select_row(win._reasoning_rows[("model-a", 4)])
        attempt = ReasoningAttempt(model="model-b", variant_index=0, prompt_index=1, mode="off",
                                   result=self.evidence(tokens=8, content="B-only evidence"))
        win._handle_reasoning_progress(ReasoningProgress(kind="probe_finished", model="model-b", completed=1, total=84, attempt=attempt))
        self.assertEqual(win._selected_reasoning_variant, ("model-a", 4))
        self.assertTrue(win._reasoning_control_heading.get_text().startswith("Exploratory control 4 · "))
        self.assertNotIn("B-only evidence", win._reasoning_detail_label.get_text())
        scope_cell = win._reasoning_model_rows["model-a"].get_child().get_child_at(3, 0)
        self.assertEqual(scope_cell.get_text(), "6 exploratory controls planned · 0 requests sent")
        self.assertEqual(scope_cell.get_tooltip_text(), "6 exploratory controls planned · 0 requests sent")
        win._reasoning_list.select_row(win._reasoning_model_rows["model-b"])
        self.assertEqual(win._selected_reasoning_variant, ("model-b", 0))
        self.assertEqual(win._reasoning_finding_heading.get_text(), "model-b")
        self.assertIn("B-only evidence", win._reasoning_detail_label.get_text())
        self.assertNotIn(("model-a", 0), win._reasoning_rows)
        win._reasoning_list.select_row(win._reasoning_model_rows["model-a"])
        self.assertEqual(win._selected_reasoning_variant, ("model-a", 0))
        self.assertIn("Off evidence is missing or incomplete", win._reasoning_interpretation.get_text())
        self.assertIn("Accepted means HTTP 200, not that the control was honored", win._reasoning_interpretation.get_text())
        win._reasoning_variants_expander.set_expanded(True)
        win._on_reasoning_selected(win._reasoning_list, None)
        self.assertFalse(win._reasoning_variants_expander.get_visible())

    def test_single_control_keeps_evidence_but_hides_variant_comparison(self):
        win = self.ready_reasoning()
        win._model_checkboxes[1].set_active(False)
        win._reasoning_sweep_check.set_active(False)
        self.start_without_worker(win)
        self.complete(win)
        self.assertEqual(list(win._reasoning_summaries), [("model-a", 0)])
        self.assertEqual(list(win._reasoning_rows), [("model-a", 0)])
        self.assertFalse(win._reasoning_variants_expander.get_visible())
        self.assertEqual(win._reasoning_model_rows["model-a"].get_child().get_child_at(3, 0).get_text(),
                         "0 exploratory controls planned · 0 requests sent")
        self.assertTrue(win._reasoning_control_heading.get_text().startswith("Configured control · "))
        self.assertIn("All three completed off requests reported zero reasoning tokens", win._reasoning_interpretation.get_text())
        self.assertFalse(win._reasoning_evidence_expander.get_expanded())
        self.assertEqual(win._reasoning_evidence_expander.get_label(), "Request evidence (6 planned checks)")
        self.assertNotIn("Off JSON:", win._reasoning_detail_label.get_text())
        self.assertIn("Off JSON:", win._reasoning_technical_label.get_text())
        self.assertIs(win._reasoning_finding_box.get_next_sibling(), win._reasoning_variants_expander)
        win._on_reasoning_selected(win._reasoning_list, None)
        self.assertFalse(win._reasoning_finding_box.get_visible())

    def test_reasoning_replacement_previews_current_plan_not_frozen_controls(self):
        win = self.ready_reasoning()
        self.start_without_worker(win)
        self.complete(win)
        original = win._snapshots["reasoning"]
        win._reasoning_sweep_check.set_active(False)
        win._reasoning_max_tokens_spin.set_value(8192)
        dialog = self.open_replacement(win)
        text = dialog.current_settings.get_text()
        for value in ("Requests planned: 12", "Max output tokens: 8192", "Parameter sweep: Disabled",
                      "Testable models: model-a, model-b"):
            self.assertIn(value, text)
        review = self.preview_text(dialog)
        rows = self.review_rows(dialog)
        self.assertEqual(rows["Max output tokens"], (str(dict(original.settings)["Max output tokens"]), "8192"))
        self.assertEqual(rows["Parameter sweep"], ("Enabled", "Disabled"))
        for model in ("model-a", "model-b"):
            self.assertEqual(rows[f"{model} planned controls"], ("7 variants", "1 variant"))
        self.assertNotIn(PROMPTS[0], review)
        for prompt in PROMPTS:
            self.assertIn(prompt, dialog.prompts_expander.get_child().get_text())
        self.assertTrue(dialog.controls_expander.get_visible())
        self.assertFalse(dialog.controls_expander.get_expanded())
        self.assertIn('model-a variant 1 off JSON:', dialog.controls_expander.get_child().get_text())
        self.assertNotIn('"reasoning_effort"', review)
        self.assertIn("Requests planned: 84", dialog.original_preview.get_text())
        self.assertIs(win._snapshots["reasoning"], original)
        dialog.cancel_button.emit("clicked")


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ReplacementReviewTests(UITestCase):
    def test_speed_preview_lists_hidden_models_effective_usage_full_prompt_and_safe_inputs(self):
        key = "preview-secret"
        win = self.ready_window(key=key, prompt="Full prompt\nSecond line " + key)
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._protocol_dropdown.set_selected(1)
        win._usage_check.set_active(False)
        win._name_entry.set_text("Profile " + key)
        win._base_entry.set_text("https://user:pass@first.test/v1?token=private#fragment")
        win._rebuild_models(["model-a", "hidden-" + key])
        for checkbox in win._model_checkboxes:
            checkbox.set_active(True)
        win._search.set_text("model-a")
        win._apply_model_filter()
        win._runs_spin.set_value(3)
        win._max_tokens_spin.set_value(512)
        win._stall_spin.set_value(25)
        win._duration_spin.set_value(90)
        dialog = self.open_replacement(win)
        text = dialog.current_settings.get_text() + dialog.prompts_expander.get_child().get_text()
        self.assertIn("Original settings unavailable", self.preview_text(dialog))
        self.assertNotIn("Full prompt", self.preview_text(dialog))
        self.assertFalse(dialog.prompts_expander.get_expanded())
        self.assertEqual(dialog.cancel_button.get_parent().get_halign(), Gtk.Align.END)
        for value in ("Profile: Profile [redacted]", "Endpoint: https://first.test/v1", "Protocol: Responses",
                      "Models: model-a, hidden-[redacted]", "Full prompt\nSecond line [redacted]",
                      "Runs per model: 3", "Max tokens: 512", "Stall timeout (s): 25.0",
                      "Max duration (s): 90.0", "Request token usage: Enabled"):
            self.assertIn(value, text)
        for value in (key, "user:pass", "token=private", "#fragment"):
            self.assertNotIn(value, text + dialog.original_preview.get_text())
        self.assertEqual(dialog.original_preview.get_text(), "Original settings unavailable for these results.")
        self.assertFalse(dialog.original_expander.get_expanded())
        self.assertTrue(dialog.has_css_class(win._window_css_class))
        self.assertIsNone(win._snapshots["latency"])
        self.assertIsInstance(next(widget for widget in self.ancestors(dialog.current_preview)
                                   if isinstance(widget, Gtk.ScrolledWindow)), Gtk.ScrolledWindow)
        dialog.cancel_button.emit("clicked")

    def test_fingerprint_preview_contains_current_fixed_and_editable_settings(self):
        win = self.ready_window(mode="fingerprints")
        win._detection_results = [parsed()]
        win._rounds_spin.set_value(4)
        win._detection_timeout_spin.set_value(45)
        dialog = self.open_replacement(win)
        text = dialog.current_settings.get_text()
        for value in ("Rounds requested: 4", "Per-response timeout (s): 45", "Samples per round: 3",
                      "Parallel responses: 1", "Update check: Disabled"):
            self.assertIn(value, text)
        self.assertNotIn("Prompt:", text)
        self.assertFalse(dialog.controls_expander.get_visible())
        dialog.close()

    def test_escape_cancels_and_returns_focus_to_result_action(self):
        win = self.ready_window()
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        trigger = win._result_actions["latency"][0]
        trigger.emit("clicked")
        dialog = win._replacement_dialog
        controllers = dialog.observe_controllers()
        controller = next(controllers.get_item(index) for index in range(controllers.get_n_items())
                          if isinstance(controllers.get_item(index), Gtk.ShortcutController))
        shortcut = controller.get_item(0)
        self.assertEqual(shortcut.get_trigger().to_string(), "Escape")
        with mock.patch.object(trigger, "grab_focus") as focus, mock.patch.object(win, "_begin_selected_test") as start:
            self.assertTrue(shortcut.get_action().activate(Gtk.ShortcutActionFlags.EXCLUSIVE, dialog, None))
        self.assertIsNone(win._replacement_dialog)
        self.assertFalse(win._replacement_pending)
        self.assertEqual(len(win._records), 1)
        self.assertEqual(win._stack.get_visible_child_name(), "results")
        self.assertTrue(trigger.get_sensitive())
        focus.assert_called_once()
        start.assert_not_called()

    def test_accept_revalidates_selection_and_ignores_repeated_stale_decisions(self):
        win = self.ready_window()
        record = RunRecord("model-a", 1, stream_result())
        win._records = [record]
        dialog = self.open_replacement(win)
        for checkbox in win._model_checkboxes:
            checkbox.set_active(False)
        with mock.patch.object(win, "_run_worker") as worker:
            dialog.replace_button.emit("clicked")
            win._finish_replacement(dialog, True)
        self.assertEqual(win._records, [record])
        self.assertEqual(win._start_requirement(), NO_MODELS)
        self.assertFalse(win._replacement_pending)
        worker.assert_not_called()

    def test_late_closed_dialog_cannot_resolve_a_new_review(self):
        win = self.ready_window()
        win._records = [RunRecord("model-a", 1, stream_result())]
        old = self.open_replacement(win)
        old.close()
        current = self.open_replacement(win)
        with mock.patch.object(win, "_begin_selected_test") as start:
            win._finish_replacement(old, True)
        start.assert_not_called()
        self.assertIs(win._replacement_dialog, current)
        self.assertTrue(win._replacement_pending)
        current.cancel_button.emit("clicked")

    def test_original_preview_redacts_arbitrary_snapshot_strings_without_mutating_snapshot(self):
        key = "snapshot-secret"
        win = self.ready_window(key=key)
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._capture_snapshot("latency", "https://user:pass@old.test/v1?token=private#fragment",
                              ["model-" + key], (("Prompt", "Old " + key),))
        original = win._snapshots["latency"]
        win._key_entry.set_text("different-current-secret")
        dialog = self.open_replacement(win)
        self.assertIn("Old [redacted]", dialog.original_preview.get_text())
        self.assertIn("model-[redacted]", dialog.original_preview.get_text())
        self.assertIn("Endpoint: https://old.test/v1", dialog.original_preview.get_text())
        self.assertNotIn(key, dialog.original_preview.get_text())
        self.assertNotIn(key, self.preview_text(dialog))
        self.assertIs(win._snapshots["latency"], original)
        self.assertEqual(dict(original.settings)["Prompt"], "Old " + key)
        dialog.cancel_button.emit("clicked")

    def test_pending_review_disables_all_result_actions_until_close(self):
        win = self.ready_window()
        win._records = [RunRecord("model-a", 1, stream_result())]
        dialog = self.open_replacement(win)
        for buttons in win._result_actions.values():
            self.assertTrue(all(not button.get_sensitive() for button in buttons))
        with mock.patch.object(win, "_begin_selected_test") as start:
            win._on_start(win._start_button)
            self.assertIs(win._replacement_dialog, dialog)
            dialog.close()
        start.assert_not_called()
        self.assertFalse(win._replacement_pending)
        self.assertTrue(win._start_button.get_sensitive())


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ReasoningRefinementEdgeTests(UITestCase):
    ready_reasoning = ReasoningWorkflowTests.ready_reasoning
    start_without_worker = ReasoningWorkflowTests.start_without_worker
    evidence = staticmethod(ReasoningWorkflowTests.evidence)
    complete = ReasoningWorkflowTests.complete

    def test_override_controls_in_preview_are_redacted_without_leaking_unrelated_overrides(self):
        key = "high"
        win = self.ready_reasoning(key=key)
        self.start_without_worker(win)
        self.complete(win)
        profile, scope, protocol = win._discovery_scope()
        override = ReasoningOverride(profile, scope, protocol, "model-a",
            '{"reasoning":{"enabled":false}}',
            '{"reasoning":{"enabled":true,"effort":"high"}}')
        unrelated = ReasoningOverride("b" * 32, scope, protocol, "other-model",
            '{"reasoning":{"enabled":false}}',
            '{"reasoning":{"enabled":true,"effort":"unrelated-private-value"}}')
        win._reasoning_overrides = (override, unrelated)
        dialog = self.open_replacement(win)
        self.assertIsNotNone(dialog)
        preview = self.preview_text(dialog) + dialog.controls_expander.get_child().get_text()
        self.assertIn('"effort":"[redacted]"', preview)
        self.assertNotIn(key, preview)
        self.assertNotIn("unrelated-private-value", preview)
        self.assertEqual(win._reasoning_overrides, (override, unrelated))
        dialog.cancel_button.emit("clicked")

    def test_new_check_resets_model_variant_selection_and_collapses_comparison(self):
        win = self.ready_reasoning()
        self.start_without_worker(win)
        self.complete(win)
        win._reasoning_variant_list.select_row(win._reasoning_rows[("model-a", 4)])
        win._reasoning_variants_expander.set_expanded(True)
        dialog = self.open_replacement(win)
        dialog.replace_button.emit("clicked")
        self.assertEqual(win._selected_reasoning_model, "model-a")
        self.assertEqual(win._selected_reasoning_variant, ("model-a", 0))
        self.assertFalse(win._reasoning_variants_expander.get_expanded())
        self.assertEqual(win._reasoning_summaries[("model-a", 0)].attempted, 0)
        win._queue_active = False

    def test_metadata_advises_without_vetoing_catalog_or_saved_controls(self):
        win = self.ready_reasoning()
        win._open_capability("model-a")
        dialog = win._capability_dialog
        self.assertIn("Support: Support is unknown", dialog.catalog_label.get_text())
        self.assertIn("Starting control: Endpoint-advertised pair", dialog.catalog_label.get_text())
        win._save_capability(dialog)
        self.assertIsNone(win._capability_dialog)
        self.assertTrue(win._start_button.get_sensitive())
        self.assertEqual(win._model_rows[0].reasoning_annotation.get_text(), "Saved reasoning override")
        win._handle_models_ok([DiscoveredModel("model-a", ('{"mandatory":true}',))], win._discovery_scope())
        self.assertTrue(win._start_button.get_sensitive())
        win._open_capability("model-a")
        dialog = win._capability_dialog
        self.assertIn("Support: Support is unknown", dialog.catalog_label.get_text())
        dialog.preset_dropdown.set_selected(dialog.preset_names.index("Thinking type"))
        win._save_capability(dialog)
        self.assertIsNone(win._capability_dialog)
        self.assertTrue(win._start_button.get_sensitive())
        self.assertEqual(win._reasoning_overrides[0].off_json, '{"thinking":{"type":"disabled"}}')

    def test_pair_names_show_exact_frozen_controls_without_inventing_findings(self):
        win = self.ready_reasoning()
        pairs = (
            ('{"reasoning_effort":"none"}', '{"reasoning_effort":"minimal"}', 'Reasoning effort (reasoning_effort): off "none" → on "minimal"'),
            ('{"reasoning":{"effort":"none"}}', '{"reasoning":{"effort":"low"}}', 'Reasoning effort (reasoning.effort): off "none" → on "low"'),
            ('{"reasoning":{"enabled":false}}', '{"reasoning":{"enabled":true}}', 'Reasoning enabled (reasoning.enabled): off false → on true'),
            ('{"thinking":{"type":"disabled"}}', '{"thinking":{"type":"enabled"}}', 'Thinking type (thinking.type): off "disabled" → on "enabled"'),
            ('{"enable_thinking":false}', '{"enable_thinking":true}', 'Thinking enabled (enable_thinking): off false → on true'),
            ('{"chat_template_kwargs":{"enable_thinking":false}}', '{"chat_template_kwargs":{"enable_thinking":true}}', 'Template thinking enabled (chat_template_kwargs.enable_thinking): off false → on true'),
            ('{"chat_template_kwargs":{"thinking":false}}', '{"chat_template_kwargs":{"thinking":true}}', 'Template thinking (chat_template_kwargs.thinking): off false → on true'),
        )
        for index, (off, on, expected) in enumerate(pairs):
            with self.subTest(index=index):
                pair = ReasoningVariant(off_json=off, on_json=on)
                name = win._reasoning_variant_name(pair, index)
                self.assertIn(expected, name)
                self.assertTrue(name.startswith("Configured control · " if index == 0 else f"Exploratory control {index} · "))
                self.assertNotIn("Accepted", name)
                self.assertNotIn("observed", name)
                self.assertEqual(pair.off_json, off)

    def test_zero_one_plural_counts_and_long_model_control_rows(self):
        model = "long-model-" * 24
        win = self.ready_reasoning(claims={model: ()})
        self.start_without_worker(win)
        win._set_reasoning_progress(0, 0)
        self.assertEqual(win._reasoning_progress_count.get_text(), "0 of 0 checks resolved · 0 requests sent · 0 checks skipped")
        win._reasoning_attempts = [ReasoningAttempt(model=model, variant_index=0, prompt_index=1, mode="off", result=self.evidence())]
        win._set_reasoning_progress(1, 1)
        self.assertEqual(win._reasoning_progress_count.get_text(), "1 of 1 check resolved · 1 request sent · 0 checks skipped")
        win._reasoning_attempts.append(ReasoningAttempt(model=model, variant_index=1, prompt_index=1, mode="off", result=self.evidence()))
        win._reasoning_attempts.append(ReasoningAttempt(model=model, variant_index=1, prompt_index=1, mode="on", skip_reason="Stopped"))
        win._reasoning_variants[model] = win._reasoning_variants[model][:2]
        win._set_reasoning_progress(3, 3)
        self.assertEqual(win._reasoning_progress_count.get_text(), "3 of 3 checks resolved · 2 requests sent · 1 check skipped")
        win._rebuild_reasoning()
        grid = win._reasoning_model_rows[model].get_child()
        self.assertEqual(grid.get_child_at(3, 0).get_text(), "1 exploratory control planned · 1 request sent")
        self.assertEqual(grid.get_child_at(3, 0).get_tooltip_text(), "1 exploratory control planned · 1 request sent")
        self.assertIn(model, grid.get_child_at(0, 0).get_text())
        self.assertFalse(grid.get_child_at(0, 0).get_selectable())
        self.assertEqual(grid.get_child_at(0, 0).get_wrap_mode(), Pango.WrapMode.WORD_CHAR)
        win._reasoning_variant_list.select_row(win._reasoning_rows[(model, 1)])
        self.assertEqual(win._selected_reasoning_variant, (model, 1))
        self.assertIn("Exploratory control 1", win._reasoning_control_heading.get_text())
        win._queue_active = False

    def test_long_source_lists_remain_secondary_actionable_and_scrollable(self):
        win = self.ready_reasoning(claims={"gpt-5.1": ()})
        value = dict(win._editable_reasoning(["gpt-5.1"]))["gpt-5.1"]
        sources = tuple(("https://docs.example.test/" + "long-path/" * 30 + str(index), "2026-12-06") for index in range(12))
        target = replace(value.target, sources=sources)
        with mock.patch.object(win, "_editable_reasoning", return_value=(("gpt-5.1", replace(value, target=target)),)):
            win._open_capability("gpt-5.1")
        dialog = win._capability_dialog
        self.assertEqual([link.get_uri() for link in dialog.source_links], [url for url, _ in sources])
        self.assertFalse(dialog.catalog_expander.get_expanded())
        dialog.catalog_expander.set_expanded(True)
        for link in dialog.source_links:
            self.assertTrue(link.get_child().get_wrap())
            self.assertIn("docs.example.test", link.get_label())
            self.assertIsInstance(next(widget for widget in self.ancestors(link) if isinstance(widget, Gtk.ScrolledWindow)), Gtk.ScrolledWindow)
        dialog.cancel_button.emit("clicked")

    def test_secret_matching_json_boolean_does_not_break_frozen_control_labels(self):
        win = self.ready_reasoning(key="true")
        self.start_without_worker(win)
        row = win._reasoning_rows[("model-a", 2)]
        win._reasoning_variant_list.select_row(row)
        self.assertEqual(win._selected_reasoning_variant, ("model-a", 2))
        self.assertIn("Redacted request controls", row.get_child().get_child_at(0, 0).get_text())
        self.assertIn("Redacted request controls", win._reasoning_control_heading.get_text())
        self.assertIn("[redacted]", win._reasoning_technical_label.get_text())
        self.assertNotIn("true", win._reasoning_technical_label.get_text())
        win._queue_active = False



@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class RemainingCritiqueRegressionTests(UITestCase):
    ready_reasoning = ReasoningWorkflowTests.ready_reasoning
    start_without_worker = ReasoningWorkflowTests.start_without_worker
    evidence = staticmethod(ReasoningWorkflowTests.evidence)
    complete = ReasoningWorkflowTests.complete

    def is_reachable(self, widget, container):
        valid, bounds = widget.compute_bounds(container)
        return (valid and bounds.get_x() >= 0 and bounds.get_y() >= 0
                and bounds.get_x() + bounds.get_width() <= container.get_width()
                and bounds.get_y() + bounds.get_height() <= container.get_height())

    def assert_reachable(self, widget, container):
        valid, bounds = widget.compute_bounds(container)
        self.assertTrue(valid)
        self.assertGreaterEqual(bounds.get_x(), 0)
        self.assertGreaterEqual(bounds.get_y(), 0)
        self.assertLessEqual(bounds.get_x() + bounds.get_width(), container.get_width())
        self.assertLessEqual(bounds.get_y() + bounds.get_height(), container.get_height())

    def test_setup_compact_empty_short_long_expanded_and_missing_key(self):
        for count, expanded, mode, key in ((0, False, "latency", "key"),
                                          (2, False, "latency", "key"),
                                          (40, False, "latency", "key"),
                                          (2, True, "latency", "key"),
                                          (2, True, "fingerprints", None)):
            with self.subTest(count=count, expanded=expanded, mode=mode):
                win = self.ready_window(mode=mode, key=key)
                win._rebuild_models(["long-model-" + "x" * 120 + str(index) for index in range(count)])
                win._connection_expander.set_expanded(expanded)
                win.set_default_size(820, 600)
                win.present()
                self.pump_until(lambda: win.get_width() == 820 and win.get_height() == 600,
                                "compact Setup allocation")
                for widget in (win._start_button, win._start_hint):
                    self.assert_reachable(widget, win)
                self.assertTrue(win._start_hint.get_wrap())
                horizontal = win._setup_scroller.get_hadjustment()
                self.assertLessEqual(horizontal.get_upper(), horizontal.get_page_size())
                content = self.scroll_child(win._setup_scroller)
                settings = self.find_label(content, "Test settings")
                adjustment = win._setup_scroller.get_vadjustment()
                adjustment.set_value(adjustment.get_upper() - adjustment.get_page_size())
                self.pump_until(lambda: self.is_reachable(settings, win._setup_scroller),
                                "Setup settings scroll recovery")
                self.assert_reachable(settings, win._setup_scroller)
                adjustment.set_value(0)
                if count:
                    win._model_checkboxes[0].set_active(True)
                    self.assertIn(win._model_checkboxes[0].get_label(), win._checked_models())
                    models_adjustment = win._models_scroll.get_vadjustment()
                    if count == 40:
                        self.assertGreater(models_adjustment.get_upper(), models_adjustment.get_page_size())
                        models_adjustment.set_value(models_adjustment.get_upper() - models_adjustment.get_page_size())
                        self.pump_until(lambda: self.is_reachable(win._model_rows[-1], win._models_scroll),
                                        "last model recovery")
                        self.assert_reachable(win._model_rows[-1], win._models_scroll)
                if key is None:
                    self.assertTrue(win._connection_expander.get_expanded())
                    self.assertEqual(win._start_requirement(), KEY_REQUIRED)
                win.destroy()

    def test_stop_visibility_and_bare_titles_cover_every_work_state(self):
        win = self.ready_window()
        for active, stopping, fetching, reviewing in ((False, False, False, False),
                                                      (False, False, True, False),
                                                      (False, False, False, True),
                                                      (True, False, False, False),
                                                      (True, True, False, False),
                                                      (False, True, False, False)):
            with self.subTest(active=active, stopping=stopping, fetching=fetching, reviewing=reviewing):
                win._queue_active, win._fetching, win._replacement_pending = active, fetching, reviewing
                win._stop_event.set() if stopping else win._stop_event.clear()
                win._update_controls()
                self.assertEqual(win._stop_button.get_visible(), active)
                self.assertEqual(win._stop_button.get_sensitive(), active and not stopping)
                for mode in ("latency", "fingerprints", "reasoning"):
                    win._show_result_state(mode, True, True)
                    win._show_result_state(mode, True, False)
                self.assertEqual([win._stack.get_pages().get_item(index).get_title() for index in range(4)],
                                 ["Setup", "Fingerprint", "Speed", "Reasoning"])
        win._fetching = win._replacement_pending = win._queue_active = False

    def test_collapsed_and_expanded_connection_summary_share_safe_accessibility(self):
        win = self.ready_window(key="private-key")
        win._base_entry.set_text("https://user:pass@first.test/v1?token=secret#fragment")
        for warning in (None, "Keyring unavailable"):
            win._key_warning = warning
            win._show_key_status()
            for expanded in (False, True):
                with self.subTest(warning=warning, expanded=expanded), self.accessible_calls() as calls:
                    win._connection_expander.set_expanded(expanded)
                    win._refresh_connection_summary()
                    text = win._connection_summary.get_text()
                    self.assertIn("https://first.test/v1", text)
                    self.assertIn("Chat Completions", text)
                    if expanded:
                        self.assertNotIn(win._key_status.get_text(), text)
                    else:
                        self.assertIn(win._key_status.get_text(), text)
                    self.assertEqual(win._connection_summary.get_tooltip_text(), text)
                    for widget in (win._connection_summary, win._connection_expander):
                        self.assertEqual(self.accessible_value(calls, widget, Gtk.AccessibleProperty.DESCRIPTION), text)
                    for secret in ("private-key", "user:pass", "token=secret", "#fragment"):
                        self.assertNotIn(secret, text)
        win._key_warning = None
        win._test_type.set_selected(0)
        win._keys.clear()
        win._show_key_status()
        win._connection_expander.set_expanded(False)
        win._refresh_connection_summary()
        self.assertIn("Required for fingerprint detection", win._connection_summary.get_text())
        win._connection_expander.set_expanded(True)
        win._refresh_connection_summary()
        self.assertNotIn("Required for fingerprint detection", win._connection_summary.get_text())

    def test_speed_runs_complete_partial_zero_failed_cancelled_and_frozen(self):
        cases = (((), 0, 0, 5, "0/5 ok · 5 not run"),
                 (("ok", "error"), 1, 1, 3, "1/5 ok · 1 failed · 3 not run"),
                 (("error",) * 5, 0, 5, 0, "0/5 ok · 5 failed"),
                 (("ok",) * 5, 5, 0, 0, "5/5 ok"),
                 (("ok", "cancelled"), 1, 0, 3, "1/5 ok · 3 not run"))
        for statuses, successful, failed, unrun, expected in cases:
            with self.subTest(statuses=statuses):
                win = self.ready_window()
                win._selected_models = ["model-a"]
                win._capture_snapshot("latency", "https://first.test/v1", ["model-a"],
                                      (("Protocol", "Chat Completions"), ("Runs per model", 5)))
                snapshot = win._snapshots["latency"]
                win._records = [RunRecord("model-a", index, stream_result(status, error="provider failure" if status == "error" else None))
                                for index, status in enumerate(statuses, 1)]
                with self.accessible_calls() as calls:
                    win._rebuild_results()
                row = win._result_rows["model-a"]
                self.assertEqual(row.get_child().get_child_at(1, 0).get_text(), expected)
                accessible = self.accessible_value(calls, row, Gtk.AccessibleProperty.LABEL)
                for value in (f"Successful runs: {successful} of 5 planned", f"Attempted: {len(statuses)}",
                              f"Failed: {failed}", f"Not run: {unrun}", "Time to first text:", " ms", " s", "Tokens/s:"):
                    self.assertIn(value, accessible)
                win._render_detail("model-a")
                interpretation = win._speed_interpretation.get_text()
                if not statuses:
                    self.assertEqual(interpretation, "No runs have finished yet. 5 planned runs remain.")
                elif not successful:
                    self.assertIn("None of 5 attempted runs succeeded out of 5 planned runs", interpretation)
                    self.assertIn("Review the errors below", interpretation)
                else:
                    self.assertIn(f"{successful} successful of {len(statuses)} attempted and 5 planned runs", interpretation)
                detail = win._detail_label.get_text()
                report = win._result_report("latency")
                for index, status in enumerate(statuses, 1):
                    human = {"ok": "Succeeded", "error": "Failed", "cancelled": "Cancelled"}[status]
                    self.assertIn(f"Run {index}: {human}", detail)
                    self.assertIn(f"Run {index}: {human}", report)
                self.assertIn(f"Successful runs: {successful}/5 planned", report)
                win._runs_spin.set_value(9)
                win._speed_runs = 9
                win._rebuild_results()
                win._render_detail("model-a")
                self.assertEqual(win._result_rows["model-a"].get_child().get_child_at(1, 0).get_text(), expected)
                self.assertEqual(win._speed_interpretation.get_text(), interpretation)
                self.assertEqual(win._result_report("latency"), report)
                self.assertIs(win._snapshots["latency"], snapshot)
                win.destroy()

    def test_result_action_hierarchy_and_compact_copy_feedback(self):
        win = self.ready_window()
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._capture_snapshot("latency", "https://first.test/v1", win._checked_models(),
                              win._current_test_settings("latency"))
        win._rebuild_results()
        for mode, buttons in win._result_actions.items():
            run, change, back, copy = buttons
            self.assertEqual([button.get_label() for button in buttons],
                             ["Replace results and run", "Change models", "Back to Setup", "Copy results"])
            self.assertTrue(run.has_css_class("destructive-action"))
            self.assertTrue(back.has_css_class("suggested-action"))
            self.assertFalse(change.has_css_class("suggested-action"))
            self.assertFalse(copy.has_css_class("suggested-action"))
            self.assertIs(run.get_parent(), change.get_parent())
            self.assertIs(run.get_parent(), back.get_parent())
            self.assertIsNot(copy.get_parent(), run.get_parent())
        win._stack.set_visible_child_name("results")
        win.set_default_size(820, 600)
        win.present()
        self.pump_until(lambda: win.get_width() == 820 and win.get_height() == 600, "compact result actions")
        feedback = win._copy_feedback["latency"]
        with mock.patch.object(win, "get_clipboard", return_value=mock.Mock()), \
                mock.patch.object(window.GLib, "timeout_add", return_value=0):
            win._copy_result_report("latency")
        self.assertTrue(feedback.get_visible())
        self.pump_until(lambda: feedback.get_width() > 0, "copy feedback allocation")
        for button in win._result_actions["latency"]:
            self.assert_reachable(button, win)
        self.assert_reachable(feedback, win)

    def test_replacement_grid_unchanged_long_prompt_and_failed_persistence(self):
        key = "grid-private-key"
        win = self.ready_window(key=key)
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._runs_spin.set_value(1)
        win._capture_snapshot("latency", "https://first.test/v1", win._checked_models(), win._current_test_settings("latency"))
        snapshot = win._snapshots["latency"]
        dialog = self.open_replacement(win)
        self.assertIn("Settings are identical to the original test.", self.preview_text(dialog))
        dialog.cancel_button.emit("clicked")
        win._prompt_view.get_buffer().set_text(("Long current prompt " + key + "\n") * 20)
        win._runs_spin.set_value(5)
        dialog = self.open_replacement(win)
        rows = self.review_rows(dialog)
        self.assertEqual(rows["Prompt"], ("Changed", "Changed — see complete current and original settings below."))
        self.assertEqual(rows["Runs per model"], ("1", "5"))
        self.assertNotIn(key, self.preview_text(dialog) + dialog.prompts_expander.get_child().get_text())
        self.assertIn("Long current prompt [redacted]", dialog.prompts_expander.get_child().get_text())
        dialog.set_default_size(620, 500)
        self.pump_until(lambda: dialog.get_width() > 0 and dialog.get_height() > 0, "replacement grid allocation")
        scroller = dialog.current_preview.get_ancestor(Gtk.ScrolledWindow)
        self.assertLessEqual(scroller.get_hadjustment().get_upper(), scroller.get_hadjustment().get_page_size())
        for button in (dialog.cancel_button, dialog.replace_button):
            self.assert_reachable(button, dialog)
        dialog.cancel_button.emit("clicked")
        self.assertIs(win._snapshots["latency"], snapshot)
        dialog = self.open_replacement(win)
        with mock.patch.object(win, "_commit_current_profile", return_value=False), mock.patch.object(win, "_run_worker") as worker:
            dialog.replace_button.emit("clicked")
        worker.assert_not_called()
        self.assertIs(win._snapshots["latency"], snapshot)
        self.assertEqual(len(win._records), 1)

    def test_same_count_changed_reasoning_payload_has_explicit_plan_row(self):
        win = self.ready_reasoning()
        win._reasoning_sweep_check.set_active(False)
        self.start_without_worker(win)
        self.complete(win)
        snapshot = win._snapshots["reasoning"]
        profile, scope, protocol = win._discovery_scope()
        win._reasoning_overrides = (ReasoningOverride(profile, scope, protocol, "model-a",
            '{"thinking":{"type":"disabled"}}', '{"thinking":{"type":"enabled"}}'),)
        dialog = self.open_replacement(win)
        rows = self.review_rows(dialog)
        self.assertEqual(rows["model-a planned controls"], ("1 variant", "1 variant · Changed"))
        self.assertNotIn("model-b planned controls", rows)
        self.assertIn('"thinking"', dialog.controls_expander.get_child().get_text())
        self.assertNotIn('"thinking"', self.preview_text(dialog))
        dialog.cancel_button.emit("clicked")
        self.assertIs(win._snapshots["reasoning"], snapshot)

    def test_reset_confirmation_valid_invalid_duplicate_cancel_and_exact_scope(self):
        for kind in ("valid", "invalid", "duplicate"):
            with self.subTest(kind=kind):
                win = self.ready_reasoning()
                profile, scope, protocol = win._discovery_scope()
                saved = ReasoningOverride(profile, scope, protocol, "model-a",
                    '{}' if kind == "invalid" else '{"enable_thinking":false}',
                    '{}' if kind == "invalid" else '{"enable_thinking":true}')
                unrelated = tuple(replace(saved, **change) for change in
                                  ({"profile_id": "b" * 32}, {"endpoint_scope": "https://other.test/v1"},
                                   {"protocol": RESPONSES}, {"model": "model-b"}))
                overrides = (saved,) * (2 if kind == "duplicate" else 1) + unrelated
                win._reasoning_overrides = overrides
                previous_config = win._last_config
                win._open_capability("model-a")
                dialog = win._capability_dialog
                self.assertTrue(dialog.remove_button.get_sensitive())
                dialog.preset_dropdown.set_selected(dialog.preset_names.index("Advanced JSON"))
                dialog.off_view.get_buffer().set_text("unsaved invalid JSON")
                self.answer_reset(win, dialog, 0)
                self.assertIs(win._capability_dialog, dialog)
                self.assertEqual(win._reasoning_overrides, overrides)
                self.assertIs(win._last_config, previous_config)
                self.assertEqual(self.buffer_text(dialog.off_view.get_buffer()), "unsaved invalid JSON")
                with mock.patch.object(window, "save_config", side_effect=OSError("reset failed reasoning-test-key")), \
                        mock.patch.object(win, "_announce_status") as announce:
                    self.answer_reset(win, dialog, 1)
                self.assertEqual(win._reasoning_overrides, overrides)
                self.assertIs(win._last_config, previous_config)
                self.assertIs(win._capability_dialog, dialog)
                self.assertIn("reset failed [redacted]", dialog.error_label.get_text())
                self.assertNotIn("reasoning-test-key", dialog.error_label.get_text())
                announce.assert_called_with(dialog.error_label.get_text())
                self.answer_reset(win, dialog, 1)
                self.assertEqual(win._reasoning_overrides, unrelated)
                self.assertIsNone(win._capability_dialog)
                win.destroy()

    def test_no_override_reset_is_disabled_and_callback_dismissal_preserves_editor(self):
        win = self.ready_reasoning()
        win._open_capability("model-a")
        dialog = win._capability_dialog
        self.assertFalse(dialog.remove_button.get_sensitive())
        with mock.patch.object(Gtk.AlertDialog, "choose") as choose, mock.patch.object(window, "save_config") as save:
            dialog.remove_button.emit("clicked")
            win._save_capability(dialog, remove=True)
        choose.assert_not_called()
        save.assert_not_called()
        self.assertIs(win._capability_dialog, dialog)
        alert = mock.Mock()
        alert.choose_finish.side_effect = GLib.Error("dismissed")
        with mock.patch.object(win, "_save_capability") as mutate:
            win._on_capability_reset_choice(dialog, alert, mock.Mock())
        mutate.assert_not_called()
        self.assertIs(win._capability_dialog, dialog)

    def test_live_off_on_errors_are_adjacent_exact_tooltip_and_clear_on_correction(self):
        win = self.ready_reasoning()
        win._open_capability("model-a")
        dialog = win._capability_dialog
        dialog.preset_dropdown.set_selected(dialog.preset_names.index("Advanced JSON"))
        controls = dialog.controls_expander.get_child()
        self.assertIs(dialog.error_label.get_parent(), controls)
        on_scroll = dialog.on_view.get_ancestor(Gtk.ScrolledWindow)
        self.assertIs(on_scroll.get_next_sibling(), dialog.error_label)
        self.assertTrue(dialog.error_label.get_focusable())
        valid = (self.buffer_text(dialog.off_view.get_buffer()), self.buffer_text(dialog.on_view.get_buffer()))
        for index, (name, view) in enumerate((("Off", dialog.off_view), ("On", dialog.on_view))):
            with self.subTest(editor=name):
                view.get_buffer().set_text("invalid JSON")
                self.assertFalse(dialog.save_button.get_sensitive())
                self.assertEqual(dialog.error_label.get_text(), f"{name} controls: correct the JSON controls below.")
                self.assertEqual(dialog.preview_label.get_text(), "Will not send: correct the JSON controls below.")
                with self.assertRaises(ValueError) as error:
                    window.validate_reasoning_controls(self.buffer_text(dialog.off_view.get_buffer()),
                                                       self.buffer_text(dialog.on_view.get_buffer()), protocol=dialog.scope[2])
                self.assertEqual(dialog.error_label.get_tooltip_text(), str(error.exception))
                view.get_buffer().set_text(valid[index])
                self.assertTrue(dialog.save_button.get_sensitive())
                self.assertEqual(dialog.error_label.get_text(), "")
                self.assertIsNone(dialog.error_label.get_tooltip_text())
        dialog.off_view.get_buffer().set_text('{"note":"reasoning-test-key"}')
        self.assertEqual(dialog.error_label.get_text(), "Do not include API keys in reasoning controls")
        self.assertNotIn("reasoning-test-key", dialog.error_label.get_text())
        self.assertIsNone(dialog.error_label.get_tooltip_text())


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ReasoningCompactRegressionTests(UITestCase):
    ready_reasoning = ReasoningWorkflowTests.ready_reasoning
    assert_reachable = RemainingCritiqueRegressionTests.assert_reachable
    is_reachable = RemainingCritiqueRegressionTests.is_reachable

    def test_compact_height_prioritizes_measured_rows_and_restores_lower_minimum(self):
        for width, height, lower in ((820, 600, 0), (1000, 760, 64)):
            with self.subTest(size=(width, height)):
                win = self.ready_reasoning(claims={f"long-model-{'x' * 80}{index}": () for index in range(3)})
                models = [box.get_label() for box in win._model_checkboxes]
                pairs = (ReasoningVariant('{"enable_thinking":false}', '{"enable_thinking":true}'),
                         ReasoningVariant('{"enable_thinking":false,"effort":"low"}',
                                          '{"enable_thinking":true,"effort":"high"}'))
                win._reasoning_variants = {model: pairs for model in models}
                win._reasoning_eligibility = win._editable_reasoning(models)
                win._reasoning_technical.set_expanded(True)
                win._reasoning_evidence_expander.set_expanded(True)
                win._reasoning_variants_expander.set_expanded(True)
                win._rebuild_reasoning()
                win._stack.set_visible_child_name("reasoning")
                win.set_default_size(width, height)
                win.present()
                pane = win._result_panes_by_mode["reasoning"]
                self.pump_until(lambda: pane.get_height() > 0 and pane.results_scroll.get_height() > 0,
                                "reasoning pane allocation")
                win._fit_result_panes("reasoning")
                self.pump_until(lambda: pane.results_scroll.get_height() >= pane.results_scroll.get_min_content_height(),
                                "reasoning table allocation")
                self.assertEqual((win.get_width(), win.get_height()), (width, height))
                self.assertEqual(win._reasoning_reading_scroll.get_min_content_height(), lower)
                self.assertGreater(pane.header_scroll.get_min_content_height(), 0)
                self.assertGreater(pane.results_scroll.get_min_content_height(), 0)
                for row in list(win._reasoning_model_rows.values())[:3 if height <= 640 else 2]:
                    valid, bounds = row.compute_bounds(pane.results_scroll)
                    self.assertTrue(valid)
                    self.assertGreaterEqual(bounds.get_y(), 0)
                    self.assertLessEqual(bounds.get_y() + bounds.get_height(), pane.results_scroll.get_height())
                scroller = win._reasoning_variant_list.get_ancestor(Gtk.ScrolledWindow)
                self.assertEqual(scroller.get_policy(), (Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.ALWAYS))
                self.assertTrue(win._reasoning_variants_expander.get_visible())
                self.assertTrue(win._reasoning_variants_expander.get_expanded())
                cue = self.find_label(win, "Scroll to compare all control variants.")
                self.assertIsNotNone(cue)
                self.assertTrue(cue.get_visible())
                self.assertTrue(cue.get_wrap())
                header_scroll = scroller.get_prev_sibling()
                self.assertIsInstance(header_scroll, Gtk.ScrolledWindow)
                self.assertIs(header_scroll.get_hadjustment(), scroller.get_hadjustment())
                self.assertEqual(header_scroll.get_policy()[0], Gtk.PolicyType.EXTERNAL)
                self.assertEqual(scroller.get_policy()[0], Gtk.PolicyType.AUTOMATIC)
                self.assertEqual(win._reasoning_reading_scroll.get_policy()[1], Gtk.PolicyType.AUTOMATIC)
                self.assertTrue(win._reasoning_reading_scroll.get_vexpand())
                if height <= 640:
                    seven = tuple(ReasoningVariant(f'{{"enable_thinking":false,"i":{index}}}',
                                                   f'{{"enable_thinking":true,"i":{index}}}')
                                  for index in range(7))
                    model = models[0]
                    win._reasoning_variants = {model: seven}
                    win._reasoning_eligibility = win._editable_reasoning([model])
                    win._rebuild_reasoning()
                    self.pump_until(lambda: len(win._reasoning_rows) == 7, "seven variant rows")
                    win._reasoning_variant_list.select_row(win._reasoning_rows[(model, 6)])
                    self.assertEqual(win._selected_reasoning_variant, (model, 6))
                    adjustment = scroller.get_vadjustment()
                    self.pump_until(lambda: adjustment.get_upper() > adjustment.get_page_size(),
                                    "seven variant scroll range")
                    adjustment.set_value(adjustment.get_upper() - adjustment.get_page_size())
                    self.pump_until(lambda: self.is_reachable(win._reasoning_rows[(model, 6)], scroller),
                                    "final variant recovery")
                    self.assert_reachable(win._reasoning_rows[(model, 6)], scroller)
                win.destroy()


if __name__ == "__main__":
    unittest.main()
