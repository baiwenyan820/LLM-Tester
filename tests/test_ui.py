from __future__ import annotations

import contextlib
import itertools
import os
import time
import unittest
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
    from llm_model_tester.api import StreamResult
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
KEY_REQUIRED = (
    "Fingerprint detection requires an API key. Enter the key supplied with this endpoint."
)
NO_MODELS = "Select at least one model."
NO_PROMPT = "Enter a prompt."
CHECKING_KEYS = "Checking saved API keys…"
FETCHING_MODELS = "Fetching models…"
ACTIVE_QUEUE = "A test is running. Stop it or wait for it to finish."
FINGERPRINT_HINT = (
    "Compares number sequences from each selected model with a fixed reference bank. "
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
        win._test_type.set_selected(0 if mode == "fingerprints" else 1)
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
        calls = []

        def capture(dialog, parent, cancellable, callback):
            calls.append((dialog, callback))

        patcher = mock.patch.object(Gtk.AlertDialog, "choose", capture)
        patcher.start()
        try:
            win._start_button.emit("clicked")
        finally:
            patcher.stop()
        return calls

    def answer_replacement(self, dialog, callback, choice) -> None:
        def finish(_dialog, _result):
            if isinstance(choice, BaseException):
                raise choice
            return choice

        with mock.patch.object(Gtk.AlertDialog, "choose_finish", finish):
            callback(dialog, None)

    def render_detection(self, win, result: ModelDetection) -> str:
        win._detection_results = [result]
        win._rebuild_fingerprints()
        row = win._fp_list.get_row_at_index(0)
        win._on_detection_selected(win._fp_list, row)
        return self.buffer_text(win._fp_detail_buffer)


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class WindowConfigTests(UITestCase):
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
            self.assertEqual(
                win2._connection_status.get_text(), "Last configuration restored."
            )
            win2._rebuild_models(["model-a", "model-b"])
            self.assertEqual(win2._checked_models(), ["model-b"])
            win2.destroy()

    def test_missing_saved_profile_falls_back_to_first(self) -> None:
        state = FakeState(make_profiles(), LastConfig(profile_id="f" * 32))
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertEqual(win._current_profile.id, "a" * 32)
            self.assertEqual(
                win._connection_status.get_text(),
                "Last configuration restored; the saved profile no longer exists.",
            )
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
            lines = win._connection_status.get_text().splitlines()
            self.assertEqual(lines[0], "Profiles file was corrupt; backed up.")
            self.assertEqual(
                lines[1],
                "Last configuration restored; the saved profile no longer exists.",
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
        self.assertEqual(win._key_requirement.get_text(), FINGERPRINT_KEY_HINT)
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
        self.assertEqual(win._key_requirement.get_text(), SPEED_KEY_HINT)
        self.assertEqual(
            win._key_entry.get_property("placeholder-text"), "Optional for local servers"
        )
        self.assertEqual(
            win._stop_button.get_tooltip_text(),
            "Stop after the current stream chunk.",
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
            self.assertEqual(win._start_requirement(), NO_MODELS)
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
                self.assertEqual(win._start_hint.get_text(), "")
                self.assertTrue(win._start_button.get_sensitive())
            win.destroy()

    def test_speed_allows_an_empty_key(self) -> None:
        win = self.ready_window(mode="latency", key=None)
        self.assertIsNone(win._start_requirement())
        self.assertTrue(win._start_button.get_sensitive())
        self.assertEqual(win._start_hint.get_text(), "")
        self.assertFalse(win._forget_button.get_sensitive())

    def test_fingerprints_require_a_key_and_report_it_next_to_the_field(self) -> None:
        win = self.ready_window(mode="fingerprints", key=None)
        self.assertEqual(win._start_requirement(), KEY_REQUIRED)
        self.assertEqual(win._start_hint.get_text(), KEY_REQUIRED)
        self.assertFalse(win._start_button.get_sensitive())
        self.assertEqual(win._key_requirement.get_text(), FINGERPRINT_KEY_HINT)
        focus = mock.patch.object(win._key_entry, "grab_focus")
        focused = focus.start()
        try:
            win._focus_requirement()
        finally:
            focus.stop()
        focused.assert_called_once()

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

    def test_no_models_focuses_model_list_and_reports_in_models_status(self) -> None:
        win = self.ready_window(mode="latency")
        for box in win._model_checkboxes:
            box.set_active(False)
        focus = mock.patch.object(win._models_list, "grab_focus")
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
        self.assertEqual(win._start_hint.get_text(), "")

        win._base_entry.set_text("bad")
        self.assertEqual(win._start_hint.get_text(), URL_ERROR)

        win._base_entry.set_text("https://first.test/v1")
        self.assertEqual(win._start_hint.get_text(), "")

        win._test_type.set_selected(0)
        self.assertEqual(win._start_hint.get_text(), KEY_REQUIRED)
        win._key_entry.set_text("typed")
        with mock.patch.object(window, "detector_problem", return_value=None):
            self.assertEqual(win._start_hint.get_text(), "")

        win._model_checkboxes[0].set_active(False)
        win._model_checkboxes[1].set_active(False)
        self.assertEqual(win._start_hint.get_text(), NO_MODELS)
        win._model_checkboxes[0].set_active(True)
        self.assertEqual(win._start_hint.get_text(), "")

    def test_keys_loaded_transition_updates_the_hint(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            self.assertEqual(win._start_hint.get_text(), CHECKING_KEYS)
            win._handle_keys_loaded(({}, None))
            self.assertEqual(win._start_hint.get_text(), NO_MODELS)
            win.destroy()


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class BulkFilterTests(UITestCase):
    def test_bulk_actions_apply_only_to_visible_filtered_models(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._handle_keys_loaded(({}, None))
            win._rebuild_models(["alpha", "beta", "alphabet", "gamma"])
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

            win._select_all_button.emit("clicked")
            self.assertEqual(win._checked_models(), ["alpha", "beta", "alphabet"])
            self.assertEqual(win._models_count.get_text(), "3 selected")

            win._clear_models_button.emit("clicked")
            self.assertEqual(win._checked_models(), ["beta"])
            self.assertEqual(win._models_count.get_text(), "1 selected")
            self.assertEqual(win._search.get_text(), "alpha")
            self.assertFalse(win._models_no_match.get_visible())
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
                and win._models_no_match.get_visible(),
                "no matching models",
            )

            self.assertEqual(win._visible_checkboxes(), [])
            self.assertTrue(win._models_no_match.get_visible())
            self.assertEqual(win._models_no_match.get_text(), NO_MATCH)
            self.assertEqual(win._checked_models(), ["beta"])

            win._select_all_button.emit("clicked")
            win._clear_models_button.emit("clicked")
            self.assertEqual(win._checked_models(), ["beta"])
            self.assertEqual(win._search.get_text(), "zzz")

            win._search.set_text("")
            self.pump_until(
                lambda: len(win._visible_checkboxes()) == 2, "cleared model filter"
            )
            self.assertFalse(win._models_no_match.get_visible())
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
            self.assertEqual(win._key_status.get_text(), "No stored key.")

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
            self.assertEqual(win._stack.get_page(win._stack.get_child_by_name("results")).get_title(), "Speed results")
            self.assertEqual(
                win._stack.get_page(win._stack.get_child_by_name("fingerprints")).get_title(),
                "Fingerprint results",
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
                    "Compare number sequences with a fixed reference bank to investigate which model "
                    "an endpoint might serve. The result is evidence, not proof of identity.",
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
        self.assertEqual(win._results_content_stack.get_visible_child_name(), "content")
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "empty")

        win._test_type.set_selected(0)
        win._queue_active = True
        win._rebuild_results()
        win._rebuild_fingerprints()
        self.assertEqual(win._results_content_stack.get_visible_child_name(), "empty")
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "content")

        win._queue_active = False
        win._detection_results = [parsed()]
        win._rebuild_fingerprints()
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "content")

        win._detection_results = []
        win._rebuild_fingerprints()
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "empty")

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

        calls = self.open_replacement(win)
        self.assertEqual(len(calls), 1)
        dialog, callback = calls[0]
        self.assertEqual(dialog.get_message(), "Replace the speed results from this session?")
        self.assertEqual(
            dialog.get_detail(),
            "Starting another speed comparison clears these results. They cannot be recovered.",
        )
        self.assertEqual(list(dialog.get_buttons()), ["Cancel", "Replace"])
        self.assertEqual(dialog.get_cancel_button(), 0)
        self.assertEqual(dialog.get_default_button(), 0)
        self.assertTrue(win._replacement_pending)
        self.assertFalse(win._start_button.get_sensitive())
        self.assertFalse(win._test_type.get_sensitive())
        self.assertFalse(win._base_entry.get_sensitive())
        self.assertFalse(win._forget_button.get_sensitive())
        self.assertFalse(win._stop_button.get_sensitive())

        focus = mock.patch.object(win._start_button, "grab_focus")
        focused = focus.start()
        try:
            self.answer_replacement(dialog, callback, 0)
        finally:
            focus.stop()
        self.assertFalse(win._replacement_pending)
        self.assertEqual([id(record) for record in win._records], tests_before)
        self.assertEqual(win._selected_model, selected_before)
        self.assertEqual(win._stack.get_visible_child_name(), "setup")
        self.assertTrue(win._start_button.get_sensitive())
        self.assertTrue(win._test_type.get_sensitive())
        focused.assert_called_once()

    def test_fingerprint_replacement_copy(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._detection_results = [parsed()]
        calls = self.open_replacement(win)
        self.assertEqual(len(calls), 1)
        dialog, _callback = calls[0]
        self.assertEqual(
            dialog.get_message(), "Replace the fingerprint results from this session?"
        )
        self.assertEqual(
            dialog.get_detail(),
            "Starting another fingerprint detection clears these results. They cannot be recovered.",
        )
        self.assertEqual(list(dialog.get_buttons()), ["Cancel", "Replace"])

    def test_dismissal_and_glib_error_behave_as_cancel(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        records_before = [id(record) for record in win._records]

        calls = self.open_replacement(win)
        dialog, callback = calls[0]
        self.answer_replacement(dialog, callback, GLib.Error("dismissed"))
        self.assertFalse(win._replacement_pending)
        self.assertEqual([id(record) for record in win._records], records_before)
        self.assertTrue(win._start_button.get_sensitive())
        self.assertTrue(win._test_type.get_sensitive())

        calls = self.open_replacement(win)
        dialog, callback = calls[0]
        self.answer_replacement(dialog, callback, 0)
        self.assertFalse(win._replacement_pending)
        self.assertEqual([id(record) for record in win._records], records_before)

    def test_active_queue_does_not_open_a_replacement_dialog(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        win._queue_active = True
        win._update_controls()
        with mock.patch.object(Gtk.AlertDialog, "choose") as choose:
            win._start_button.emit("clicked")
        choose.assert_not_called()
        self.assertEqual(len(win._records), 1)
        self.assertFalse(win._replacement_pending)
        win._queue_active = False

    def test_pending_decision_blocks_a_second_dialog_and_configuration_edits(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        calls = self.open_replacement(win)
        self.assertEqual(len(calls), 1)
        with mock.patch.object(Gtk.AlertDialog, "choose") as choose:
            win._start_button.emit("clicked")
        choose.assert_not_called()
        self.assertTrue(win._replacement_pending)
        self.assertFalse(win._base_entry.get_sensitive())
        self.assertFalse(win._test_type.get_sensitive())
        self.assertFalse(win._start_button.get_sensitive())
        self.assertFalse(win._stop_button.get_sensitive())
        win._replacement_pending = False

    def test_close_clears_pending_and_ignores_a_late_replacement_callback(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        worker = self.patch_worker(win)
        calls = self.open_replacement(win)
        dialog, callback = calls[0]
        self.assertTrue(win._replacement_pending)

        win._on_close_request(win)
        self.assertFalse(win._replacement_pending)
        self.answer_replacement(dialog, callback, 1)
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
        ), mock.patch.object(Gtk.AlertDialog, "choose") as choose:
            win._start_button.emit("clicked")
        choose.assert_not_called()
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
        with mock.patch.object(Gtk.AlertDialog, "choose") as choose:
            win._start_button.emit("clicked")
        choose.assert_not_called()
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
        worker = self.patch_worker(win)

        calls = self.open_replacement(win)
        dialog, callback = calls[0]
        win._base_entry.set_text("bad")
        self.answer_replacement(dialog, callback, 1)
        self.assertEqual(len(win._records), 2)
        self.assertEqual(win._selected_model, selected)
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

        calls = []
        with mock.patch.object(window, "save_config", side_effect=fail_second), mock.patch.object(
            Gtk.AlertDialog, "choose", lambda dialog, parent, cancellable, callback: calls.append((dialog, callback))
        ):
            win._start_button.emit("clicked")
            dialog, callback = calls[0]
            self.answer_replacement(dialog, callback, 1)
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
        worker = self.patch_worker(win)

        calls = self.open_replacement(win)
        dialog, callback = calls[0]
        self.answer_replacement(dialog, callback, 1)
        self.pump_until(lambda: worker.call_count == 1, "worker start")
        self.assertEqual(win._records, [])
        self.assertEqual(win._selected_model, "model-a")
        self.assertEqual(win._speed_interpretation.get_text(), "model-a: no runs have finished yet.")
        self.assertEqual(win._detection_results, before_detection)
        self.assertEqual(win._selected_models, ["model-a", "model-b"])
        self.assertTrue(win._queue_active)
        self.assertEqual(win._stack.get_visible_child_name(), "results")
        self.assertEqual(win._results_content_stack.get_visible_child_name(), "content")
        self.assertTrue(win._progress.get_visible())
        self.assertEqual(win._progress.get_fraction(), 0.0)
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

        calls = self.open_replacement(win)
        dialog, callback = calls[0]
        self.answer_replacement(dialog, callback, 1)
        self.assertEqual(win._detection_results, [])
        self.assertIsNone(win._selected_detection_model)
        self.assertEqual(len(win._records), 1)
        self.assertEqual(win._selected_models, ["model-a"])
        self.assertTrue(win._queue_active)
        self.assertEqual(win._stack.get_visible_child_name(), "fingerprints")
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "content")
        self.assertTrue(win._fp_progress.get_visible())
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
        self.assertEqual(
            win._detection_interpretation(result),
            "Bank-First ranked first in the latest scored round, with 75% calibrated "
            "probability within the reference bank. This is not a probability that the "
            "endpoint's identity is verified.",
        )

    def test_partial_detection_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        round_ = scored_round(label="Partial sample ranking")
        round_["analysis"]["used_outputs"] = 1
        result = parsed([round_])
        self.assertEqual(result.confidence_status, "Partial")
        self.assertEqual(
            win._detection_interpretation(result),
            "Bank-First ranked first, but only 1 of 3 samples were valid in that round. "
            "This is partial evidence; calibrated confidence is unavailable. Review sample "
            "errors before deciding whether to rerun.",
        )

    def test_not_a_model_reply_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([scored_round(label="Not like a language model reply")])
        self.assertEqual(
            win._detection_interpretation(result),
            "The detector flagged the latest scored replies as not looking like normal "
            "language-model replies. Do not treat its candidate ranking as identity evidence.",
        )

    def test_uncalibrated_interpretation_never_claims_confidence(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([scored_round(label="Uncalibrated ranking")])
        text = win._detection_interpretation(result)
        self.assertEqual(
            text,
            "Bank-First ranked first, but this ranking has no calibrated confidence. "
            "Treat it as a lead relative to the reference bank, not proof of identity.",
        )
        self.assertNotIn("calibrated probability", text)

    def test_not_scored_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([])
        self.assertEqual(result.confidence_status, "Not scored")
        self.assertEqual(
            win._detection_interpretation(result),
            "No round produced a candidate ranking. Review the errors below before trying again.",
        )

    def test_later_unscored_round_is_reported_without_losing_retained_evidence(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([scored_round(1), no_score_round(2)])
        self.assertEqual(result.confidence_status, "75%")
        text = win._detection_interpretation(result)
        self.assertIn("75% calibrated probability", text)
        self.assertIn(
            "A later round did not produce a ranking; the candidate above comes from round 1.",
            text,
        )

    def test_cancelled_and_failed_evidence_is_appended(self) -> None:
        win = self.ready_window(mode="fingerprints")
        cancelled = parsed(cancelled=True)
        text = win._detection_interpretation(cancelled)
        self.assertIn("Detection was stopped; completed evidence is retained.", text)
        self.assertNotIn("calibrated probability", win._detection_interpretation(parsed([], cancelled=True)))

        failed = parsed([no_score_round(1, "connection reset")])
        failed_text = win._detection_interpretation(failed)
        self.assertEqual(failed.confidence_status, "Failed")
        self.assertEqual(
            failed_text,
            "No round produced a candidate ranking. Review the errors below before trying again. "
            "Some detection work failed. Review the errors below and check the connection, key "
            "and timeout before retrying.",
        )
        self.assertNotIn("calibrated probability", failed_text)

    def test_failed_no_score_keeps_status_outside_the_empty_stack(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._queue_active = True
        win._rebuild_fingerprints()
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "content")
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
        self.assertIn("75.0%", calibrated)
        self.assertIn("25.0%", calibrated)
        self.assertNotIn("score 0.100", calibrated)

        uncalibrated = self.render_detection(
            win, parsed([scored_round(label="Uncalibrated ranking")])
        )
        self.assertIn("score 0.100", uncalibrated)
        self.assertNotIn("%", uncalibrated)

        round_ = scored_round(label="Partial sample ranking")
        round_["analysis"]["used_outputs"] = 1
        partial = self.render_detection(win, parsed([round_]))
        self.assertIn("score 0.100", partial)
        self.assertNotIn("%", partial)

    def test_detection_interpretation_is_shown_once_above_raw_detail(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed()
        detail = self.render_detection(win, result)
        interpretation = win._detection_interpretation(result)
        self.assertEqual(win._fp_interpretation.get_text(), interpretation)
        self.assertIn("Bank-First", detail)
        self.assertNotIn(interpretation, detail)

    def test_speed_interpretations_cover_zero_attempts_failures_and_success(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = []
        win._rebuild_results()
        win._render_detail("model-a")
        self.assertEqual(
            win._speed_interpretation.get_text(),
            "model-a: no runs have finished yet.",
        )

        win._records = [
            RunRecord("model-a", 1, stream_result(status="error", error="HTTP 500", http_status=500))
        ]
        win._rebuild_results()
        win._render_detail("model-a")
        self.assertEqual(
            win._speed_interpretation.get_text(),
            "model-a: none of 1 attempted runs succeeded. Review the errors below before comparing timings.",
        )

        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        win._render_detail("model-a")
        interpretation = win._speed_interpretation.get_text()
        self.assertEqual(
            interpretation,
            "model-a: 1 of 1 attempted runs succeeded. Median time to first text: 100.0 ms; "
            "median total duration: 0.500 s. Speed does not measure answer quality.",
        )
        self.assertNotIn(interpretation, self.buffer_text(win._detail_buffer))
        self.assertIn("Model: model-a", self.buffer_text(win._detail_buffer))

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
        win._handle_progress(
            Progress("run_started", model="model-a", run_index=1, completed=0, total=4)
        )
        self.assertEqual(win._progress.get_fraction(), 0.0)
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

    def test_speed_terminal_statuses_and_failure(self) -> None:
        win = self.ready_window(mode="latency")
        win._queue_active = True
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._handle_progress(
            Progress("queue_done", completed=1, total=1, reason="completed")
        )
        self.assertEqual(
            win._run_status.get_text(),
            "Finished: 1 of 1 runs succeeded. Select a model to review its results.",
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
        win._handle_progress(Progress("queue_done", completed=1, total=2, reason="auth"))
        self.assertEqual(win._run_status.get_text(), AUTH_TEXT)
        self.assertEqual(len(win._records), 1)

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
        win._handle_detection_progress(
            DetectionProgress("queue_done", reason="auth", completed=0, total=1)
        )
        self.assertEqual(win._fp_status.get_text(), AUTH_TEXT)

        win._queue_active = True
        win._handle_detection_progress(
            DetectionProgress("queue_done", reason="completed", completed=2, total=2)
        )
        self.assertEqual(win._fp_status.get_text(), "Finished: 2 models.")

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
            self.assertNotIn(win._setup_scroller, list(self.ancestors(win._start_button)))
            self.assertNotIn(win._setup_scroller, list(self.ancestors(win._start_hint)))
            self.assertIs(
                win._start_button.get_parent().get_parent(),
                win._setup_scroller.get_parent(),
            )
            self.assertIs(win._start_hint.get_parent(), win._start_button.get_parent())
            win.destroy()

    def test_reduced_width_panes_share_horizontal_adjustment(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win.set_default_size(820, 600)
            self.assertEqual(win.get_default_size(), (820, 600))
            for listbox in (win._results_list, win._fp_list):
                paned = listbox.get_ancestor(Gtk.Paned)
                self.assertIsNotNone(paned)
                self.assertTrue(paned.get_shrink_start_child())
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
                self.accessible_value(calls, win._detail_view, Gtk.AccessibleProperty.LABEL),
                "Speed comparison details",
            )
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
                win._start_hint.get_text(),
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
                "Base URL": win._base_entry,
                "API key": win._key_entry,
                "Prompt": win._prompt_view,
                "Rounds": win._rounds_spin,
                "Timeout (s)": win._detection_timeout_spin,
            }
            for text, widget in associations.items():
                label = self.find_label(win, text)
                self.assertIsNotNone(label, text)
                self.assertIs(label.get_mnemonic_widget(), widget, text)
            win.destroy()

    def test_essential_guidance_uses_normal_theme_contrast(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            for widget in (
                win._start_hint,
                win._mode_hint,
                win._key_requirement,
                win._connection_status,
                win._models_status,
                win._models_no_match,
                win._run_status,
                win._fp_status,
                win._speed_interpretation,
                win._fp_interpretation,
            ):
                self.assertFalse(widget.has_css_class("dim-label"))
            win.destroy()

    def test_fingerprint_header_tooltips_and_long_value_tooltips(self) -> None:
        win = self.ready_window(mode="fingerprints")
        content = win._fp_content_stack.get_child_by_name("content")
        self.assertEqual(
            self.find_label(content, "Rounds").get_tooltip_text(),
            "Scored rounds / requested rounds.",
        )
        self.assertEqual(
            self.find_label(content, "Latest candidate").get_tooltip_text(),
            "First candidate in the latest scored round.",
        )
        self.assertEqual(
            self.find_label(content, "Confidence").get_tooltip_text(),
            "Calibrated probability within the reference bank, not proof of identity.",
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
            self.assertIn(row.model_name, self.buffer_text(win._detail_buffer))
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
        self.assertIn("HTTP 401", self.buffer_text(win._detail_buffer))
        second_row = win._results_list.get_row_at_index(1)
        win._results_list.select_row(second_row)
        win._on_result_selected(win._results_list, second_row)
        self.assertIn("no runs have finished yet", win._speed_interpretation.get_text())


if __name__ == "__main__":
    unittest.main()
