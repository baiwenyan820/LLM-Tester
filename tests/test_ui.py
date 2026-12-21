from __future__ import annotations

import contextlib
import itertools
import json
import os
import threading
import time
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from tempfile import TemporaryDirectory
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
    from llm_model_tester.fingerprint import DetectionProgress, FingerprintBankUpdateSession, InstalledBank, UpdateCheck, UpdateProgress
    from llm_model_tester.profiles import DEFAULT_PROMPT, LastConfig, Profile, SessionKeyStore, new_profile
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

URL_ERROR = "Enter a full address starting with http:// or https://."
URL_REQUIRED = "Enter the API address you were given."
KEY_REQUIRED = "Enter an API key for fingerprint detection."
NO_MODELS = "Select at least one model in Models."
FETCH_MODELS = "Fetch models, then select at least one."
NO_PROMPT = "Enter a prompt to start."
FETCH_ERROR = "Could not fetch models. Check the API address and API key, then try again."
CHECKING_KEYS = "Checking saved API keys…"
FETCHING_MODELS = "Fetching models…"
ACTIVE_QUEUE = "A test is running. Stop it or wait for it to finish."
FINGERPRINT_HINT = (
    "Compares each model's number answers with a library of known models. "
    "Results are likely matches, not verified identity."
)
SPEED_HINT = (
    "Measures how quickly each model starts answering and how long its answer takes. "
    "It does not judge answer quality."
)
NO_MATCH = "No models match this filter."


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
    ttft_ms: float | None = 100.0,
) -> StreamResult:
    return StreamResult(
        status=status,
        first_byte_ms=80.0,
        ttft_ms=ttft_ms,
        total_ms=500.0,
        tokens=3 if status == "ok" else None,
        tps=6.0 if status == "ok" else None,
        decode_tps=6.0 if status == "ok" else None,
        gap_p50_ms=20.0,
        gap_p95_ms=20.0,
        gap_max_ms=20.0,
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


class FakeBankUpdateSession:
    def __init__(self, emit):
        self.emit = emit
        self.running = False
        self.stopped = False
        self.skip_reason = None

    def check_only(self, skip_reason=None):
        self.skip_reason = skip_reason
        self.emit(UpdateProgress("failed" if skip_reason else "current",
            installed_version="0.0.1796327400986", built_at="2026-12-03T19:16:16.149Z",
            models=42, message=f"Update unavailable: {skip_reason}" if skip_reason else ""))

    def update_now(self):
        self.running = True

    def stop(self):
        self.stopped = True


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class UITestCase(unittest.TestCase):
    def patches(self, state: FakeState, **overrides):
        values = {
            "load_profiles": state.load_profiles,
            "save_profiles": state.save_profiles,
            "load_config": state.load_config,
            "save_config": state.save_config,
            "make_key_store": SessionKeyStore,
            "FingerprintBankUpdateSession": FakeBankUpdateSession,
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

    def make_window(self):
        app = Gtk.Application(
            application_id=f"com.devbulk.LlmModelTesterTest{next(_ids)}"
        )
        app.register(None)
        win = window.MainWindow(application=app)
        self.addCleanup(self._dispose_window, win)
        return app, win

    @staticmethod
    def _dispose_window(win) -> None:
        dialog = win._replacement_dialog
        if dialog is not None:
            dialog.close()
        dialog = win._close_review_dialog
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
        return self.make_window()

    def ready_window(
        self,
        *,
        mode: str = "latency",
        key: str | None = "stored-key",
        prompt: str = "Hi",
    ):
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

    @staticmethod
    def child_widgets(widget):
        children = []
        child = widget.get_first_child()
        while child is not None:
            children.append(child)
            child = child.get_next_sibling()
        if isinstance(widget, Gtk.Expander):
            content = widget.get_child()
            if content is not None and all(item is not content for item in children):
                children.append(content)
        return children

    def find_widget(self, root, predicate):
        if predicate(root):
            return root
        for child in self.child_widgets(root):
            found = self.find_widget(child, predicate)
            if found is not None:
                return found
        return None

    def find_label(self, root, text: str):
        return self.find_widget(
            root,
            lambda widget: isinstance(widget, Gtk.Label) and widget.get_text() == text,
        )

    def descendants(self, root):
        result = [root]
        for child in self.child_widgets(root):
            result.extend(self.descendants(child))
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
            _app, win = self.make_window()
            win._test_type.set_selected(0)
            win._on_test_type_selected(win._test_type, None)
            win._runs_spin.set_value(7)
            win._max_tokens_spin.set_value(512)
            win._stall_spin.set_value(45)
            win._duration_spin.set_value(240)
            win._usage_check.set_active(False)
            win._rounds_spin.set_value(3)
            win._detection_timeout_spin.set_value(90)
            win._detection_stall_spin.set_value(75)
            win._prompt_view.get_buffer().set_text("Restored prompt")
            win._profile_dropdown.set_selected(1)
            win._rebuild_models(["model-a", "model-b"])
            win._model_checkboxes[1].set_active(True)
            win._save_config()
            win.destroy()

            self.assertEqual(state.config.profile_id, "b" * 32)
            self.assertEqual(state.config.detection_stall_timeout_s, 75)
            self.assertEqual(state.config.test_type, "fingerprints")
            self.assertEqual(state.config.selected_models, ("model-b",))

            _app2, win2 = self.make_window()
            self.assertEqual(win2._test_type.get_selected(), 0)
            self.assertEqual(win2._runs_spin.get_value_as_int(), 7)
            self.assertEqual(win2._max_tokens_spin.get_value_as_int(), 512)
            self.assertEqual(win2._stall_spin.get_value_as_int(), 45)
            self.assertEqual(win2._duration_spin.get_value_as_int(), 240)
            self.assertFalse(win2._usage_check.get_active())
            self.assertEqual(win2._rounds_spin.get_value_as_int(), 3)
            self.assertEqual(win2._detection_timeout_spin.get_value_as_int(), 90)
            self.assertEqual(win2._detection_stall_spin.get_value_as_int(), 75)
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
            _app, win = self.make_window()
            self.assertEqual(win._current_profile.id, "a" * 32)
            self.assertEqual(win._connection_status.get_text(), "")
            self.assertFalse(win._connection_status.get_visible())
            self.assertIn(
                "Last configuration restored; the saved connection no longer exists.",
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
            _app, win = self.make_window()
            self.assertIn("Last configuration restored.", win._profile_caption.get_text())
            self.assertTrue(win._commit_current_profile())
            self.assertNotIn("Last configuration restored.", win._profile_caption.get_text())
            self.assertEqual(win._restored_note, "")
            win.destroy()

    def test_absent_config_file_starts_with_defaults_without_a_message(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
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
            _app, win = self.make_window()
            win._prompt_view.get_buffer().set_text("Edited before fetching")
            win._save_config()
            self.assertEqual(state.config.selected_models, ("model-b",))
            win.destroy()

    def test_missing_saved_profile_warns_even_with_profile_messages(self) -> None:
        state = FakeState(make_profiles(), LastConfig(profile_id="f" * 32))

        def load_with_warning():
            return list(state.profiles), "Saved connections file was corrupt; backed up."

        with self.patches(state, load_profiles=load_with_warning):
            _app, win = self.make_window()
            self.assertEqual(
                win._connection_status.get_text(),
                "Saved connections file was corrupt; backed up.",
            )
            self.assertIn(
                "Last configuration restored; the saved connection no longer exists.",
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
            _app, win = self.make_window()
            win._rebuild_models(["model-b"])
            self.assertEqual(win._checked_models(), ["model-b"])
            win.destroy()

    def test_save_failure_is_reported_without_crashing(self) -> None:
        state = FakeState(make_profiles())

        def fail(_config: LastConfig) -> None:
            raise OSError("disk full")

        with self.patches(state, save_config=fail):
            _app, win = self.make_window()
            self.assertFalse(win._save_config())
            self.assertEqual(
                win._connection_status.get_text(),
                "Could not save settings: disk full",
            )
            win.destroy()

    def test_config_save_returns_true_on_success(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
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
            win._usage_caption.get_text(), "Responses always reports token counts."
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
            _app, win = self.make_window()
            choices = win._test_type.get_model()
            self.assertEqual([choices.get_string(index) for index in range(choices.get_n_items())],
                             ["Fingerprint detection", "Speed comparison"])
            win._test_type.set_selected(0)
            self.assertEqual(win._test_type_value(), "fingerprints")
            win._test_type.set_selected(1)
            self.assertEqual(win._test_type_value(), "latency")
            win.destroy()

    def test_removed_reasoning_mode_restores_fingerprint_setup(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"version": 2, "test_type": "reasoning",
                                       "profile_id": "a" * 32, "rounds": 4,
                                       "selected_models": ["model-b"]}), encoding="utf-8")
            config = window.load_config(path)
            state = FakeState(make_profiles(), config)
            with self.patches(state):
                _app, win = self.make_window()
                self.assertEqual(win._test_type.get_selected(), 0)
                self.assertEqual(win._test_type_value(), "fingerprints")
                self.assertEqual(win._test_stack.get_visible_child_name(), "fingerprints")
                self.assertEqual(win._stack.get_visible_child_name(), "setup")
                self.assertEqual(win._rounds_spin.get_value_as_int(), 4)
                win._handle_keys_loaded(({}, None))
                win._handle_models_ok([DiscoveredModel("model-a"), DiscoveredModel("model-b")],
                                      win._discovery_scope())
                self.assertEqual(win._checked_models(), ["model-b"])
                self.assertFalse(win._queue_active)
                self.assertIsNone(win._fingerprint_session)
                win.destroy()

    def test_fingerprint_mode_controls_copy(self) -> None:
        win = self.ready_window(mode="fingerprints")
        self.assertEqual(win._test_stack.get_visible_child_name(), "fingerprints")
        self.assertEqual(win._start_label_text, "Start fingerprint detection")
        self.assertEqual(win._start_button.get_label(), "_Start fingerprint detection")
        self.assertEqual(win._mode_hint.get_text(), FINGERPRINT_HINT)
        self.assertEqual(win._key_status.get_text(), "Key stored securely.")
        self.assertNotIn("Required for fingerprint detection", win._key_status.get_text())
        self.assertEqual(win._key_entry.get_property("placeholder-text"), "")
        self.assertEqual(
            win._key_entry.get_tooltip_text(),
            "Stored key. Enter a new key to replace it.",
        )
        self.assertEqual(
            win._stop_button.get_tooltip_text(),
            "Stop the detector and keep completed models.",
        )

    def test_speed_mode_controls_copy(self) -> None:
        win = self.ready_window(mode="latency")
        self.assertEqual(win._test_stack.get_visible_child_name(), "latency")
        self.assertEqual(win._start_label_text, "Start speed comparison")
        self.assertEqual(win._start_button.get_label(), "_Start speed comparison")
        self.assertEqual(win._mode_hint.get_text(), SPEED_HINT)
        self.assertEqual(win._key_status.get_text(), "Key stored securely.")
        self.assertNotIn("Required for fingerprint detection", win._key_status.get_text())
        self.assertEqual(win._key_entry.get_property("placeholder-text"), "")
        self.assertEqual(
            win._key_entry.get_tooltip_text(),
            "Stored key. Enter a new key to replace it.",
        )
        self.assertEqual(
            win._stop_button.get_tooltip_text(),
            "Stop after the current stream chunk.",
        )

    def test_key_status_combines_fingerprint_requirement_and_effective_key(self) -> None:
        win = self.ready_window(mode="fingerprints", key=None)
        self.assertEqual(win._key_entry.get_property("placeholder-text"), "")
        self.assertEqual(
            win._key_status.get_text(),
            "No saved key. Required for fingerprint detection.",
        )

        win._key_entry.set_text("typed-key")
        self.assertEqual(win._key_status.get_text(), "Key entered. It will be saved when you leave this field.")
        win._test_type.set_selected(1)
        self.assertEqual(win._key_status.get_text(), "Key entered. It will be saved when you leave this field.")
        win._test_type.set_selected(0)
        self.assertEqual(win._key_status.get_text(), "Key entered. It will be saved when you leave this field.")

        win._key_entry.set_text("")
        self.assertEqual(
            win._key_status.get_text(),
            "No saved key. Required for fingerprint detection.",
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
            _app, win = self.make_window()
            self.assertEqual(win._test_type.get_selected(), 1)
            self.assertEqual(win._test_type_value(), "latency")
            self.assertEqual(win._test_stack.get_visible_child_name(), "latency")
            self.assertEqual(win._start_label_text, "Start speed comparison")
            self.assertEqual(win._start_button.get_label(), "_Start speed comparison")
            win.destroy()


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ReadinessTests(UITestCase):
    def test_forgetting_stored_fingerprint_key_opens_connection(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._load_profile_fields(win._current_profile)
        self.assertFalse(win._connection_expander.get_expanded())
        self.assertEqual(win._key_entry.get_text(), "")
        dialog_mock = mock.MagicMock()
        with mock.patch.object(window.Gtk, "AlertDialog", return_value=dialog_mock), \
                mock.patch.object(win._key_mutations, "clear") as clear:
            win._on_forget_key(win._forget_button)
            dialog_mock.set_message.assert_called_once_with("Forget API key?")
            choice = mock.Mock()
            choice.choose_finish.return_value = 1
            win._on_forget_key_choice(choice, None)
        clear.assert_called_once_with(win._current_profile.id)
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertEqual(win._start_requirement(), KEY_REQUIRED)
        self.assertFalse(win._start_button.get_sensitive())

    def test_successful_fetch_keeps_missing_fingerprint_key_recoverable(self) -> None:
        win = self.ready_window(mode="fingerprints", key=None)
        with mock.patch.object(window.GLib, "idle_add") as idle, \
                mock.patch.object(win, "_announce_status") as announce:
            win._handle_models_ok([DiscoveredModel("available")], win._discovery_scope())
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertFalse(win._fetch_focus_hint)
        self.assertEqual(win._checked_models(), ["available"])
        self.assertEqual(win._start_requirement(), KEY_REQUIRED)
        self.assertNotIn("Focus moved", win._models_status.get_text())
        announce.assert_called_once_with(
            "1 model found. Focus moved to the first model; press Space to toggle it."
        )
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

    def test_optional_keys_keep_restored_speed_collapsed(self) -> None:
        state = FakeState(make_profiles(), LastConfig(profile_id="a" * 32, test_type="latency"))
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
            _app, win = self.make_window()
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
            win._test_type.set_selected(0)
            win._update_controls()
            self.assertEqual(win._start_requirement(), KEY_REQUIRED)
            self.assertFalse(win._start_button.get_sensitive())
            win._key_entry.set_text("typed-key")
            self.assertEqual(win._start_requirement(), FETCH_MODELS)
            win._rebuild_models(["model-a"])
            win._model_checkboxes[0].set_active(False)
            self.assertEqual(win._start_requirement(), NO_MODELS)
            win._model_checkboxes[0].set_active(True)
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
            _app, win = self.make_window()
            for widget in (win._search, win._select_all_button, win._clear_models_button):
                self.assertFalse(widget.get_sensitive())
            self.assertEqual(win._models_count.get_text(), "")
            self.assertIs(win._models_list.get_row_at_index(0), win._models_placeholder)
            self.assertFalse(win._models_placeholder.get_selectable())
            self.assertFalse(win._models_placeholder.get_activatable())
            self.assertTrue(win._models_placeholder.get_visible())
            self.assertEqual(
                win._models_placeholder_label.get_text(),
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
            self.assertEqual(win._models_count.get_text(), "2 shown · 0 selected")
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
                win._models_placeholder_label.get_text(),
                "No models are available to select. Check the message above, then fetch again.",
            )
            self.assertEqual(win._models_count.get_text(), "")
            self.assertEqual(win._start_hint.get_text(), FETCH_MODELS)
            win.destroy()

    def test_fetch_reveals_first_model_or_fetch_button(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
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
            _app, win = self.make_window()
            win._handle_keys_loaded(({}, None))
            win._test_type.set_selected(1)
            with mock.patch.object(win, "_announce_status") as announce:
                win._handle_models_ok([DiscoveredModel(model) for model in ["only-model"]], win._discovery_scope())
            self.assertEqual(win._models_status.get_text(), "1 model found.")
            announce.assert_called_once_with(
                "1 model found. Focus moved to the first model; press Space to toggle it."
            )
            self.assertTrue(win._fetch_focus_hint)
            self.assertEqual(win._checked_models(), ["only-model"])

            win._model_checkboxes[0].set_active(False)
            self.assertEqual(win._models_status.get_text(), "1 model found.")
            self.assertFalse(win._fetch_focus_hint)

            with mock.patch.object(win, "_announce_status") as announce:
                win._handle_models_ok([DiscoveredModel(model) for model in ["alpha", "beta"]], win._discovery_scope())
            self.assertEqual(win._models_status.get_text(), "2 models found.")
            announce.assert_called_once_with(
                "2 models found. Focus moved to the first model; press Space to toggle it."
            )
            win._search.set_text("alpha")
            self.pump_until(
                lambda: win._models_status.get_text() == "2 models found." and not win._fetch_focus_hint,
                "filter change clears the fetch hint",
            )
            self.assertFalse(win._fetch_focus_hint)

            win._handle_models_error("Network down", win._discovery_scope())
            win._model_checkboxes[0].set_active(True)
            win._search.set_text("")
            win._on_search_changed(win._search)
            self.assertEqual(win._models_status.get_text(), FETCH_ERROR)
            self.assertTrue(win._models_error_details.get_visible())
            self.assertFalse(win._models_error_details.get_expanded())
            self.assertEqual(win._models_error_detail_label.get_text(), "Network down")
            win.destroy()

    def test_delayed_stale_search_callback_does_not_clear_the_fetch_hint(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
            win._handle_keys_loaded(({}, None))
            win._test_type.set_selected(1)
            win._handle_models_ok([DiscoveredModel(model) for model in ["alpha", "beta"]], win._discovery_scope())
            win._search.set_text("alpha")
            self.pump_until(
                lambda: win._models_count.get_text() == "1 shown · 0 selected",
                "initial filter application",
            )

            win._handle_models_ok([DiscoveredModel(model) for model in ["alpha", "beta"]], win._discovery_scope())
            self.assertEqual(win._models_status.get_text(), "2 models found.")
            win._on_search_changed(win._search)
            self.assertEqual(win._models_status.get_text(), "2 models found.")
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
            "No saved key. Required for fingerprint detection.",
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
            "No saved key. Required for fingerprint detection.",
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
        problem = "Fingerprint detector is not installed. Reinstall LLM Model Tester, then try again."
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
            _app, win = self.make_window()
            self.assertEqual(win._start_hint.get_text(), CHECKING_KEYS)
            win._handle_keys_loaded(({}, None))
            self.assertEqual(win._start_hint.get_text(), KEY_REQUIRED)
            win.destroy()

    def test_first_use_sequences_key_fetch_selection_and_settings(self) -> None:
        _app, win = self.patched_window(FakeState(make_profiles()))
        self.assertFalse(win._selected_expander.get_visible())
        self.assertEqual(win._selected_list.get_text(), "")
        self.assertEqual(win._setup_step, "models")
        self.assertFalse(win._connection_expander.get_expanded())
        self.assertTrue(win._models_expander.get_expanded())
        self.assertFalse(win._start_expander.get_expanded())

        win._models_expander.set_expanded(False)
        self.assertFalse(win._models_expander.get_expanded())
        self.assertFalse(win._connection_expander.get_expanded())
        win._connection_expander.set_expanded(True)
        self.assertEqual(win._setup_step, "connection")
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertFalse(win._models_expander.get_expanded())
        win._models_expander.set_expanded(True)
        self.assertEqual(win._setup_step, "models")
        self.assertFalse(win._connection_expander.get_expanded())

        win._handle_keys_loaded(({}, None))
        win._test_type.set_selected(0)
        self.assertEqual(win._start_requirement(), KEY_REQUIRED)
        with mock.patch.object(win._key_entry, "grab_focus") as focus:
            win._focus_requirement()
        focus.assert_called_once()
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertFalse(win._models_expander.get_expanded())
        self.assertFalse(win._start_expander.get_expanded())
        self.assertFalse(win._advanced_connection.get_expanded())
        win._advanced_connection.set_expanded(True)
        advanced_content = self.descendants(win._advanced_connection.get_child())
        for widget in (win._name_entry, win._protocol_dropdown, win._protocol_help):
            self.assertIn(widget, advanced_content)
        for widget in (win._profile_dropdown, win._new_button, win._delete_button,
                       win._base_entry, win._base_url_hint, win._key_entry,
                       win._forget_button, win._profile_caption):
            self.assertNotIn(widget, advanced_content)
        win._advanced_connection.set_expanded(False)
        page = self.scroll_child(win._setup_scroller)
        self.assertIs(win._profile_caption.get_parent(), page)
        self.assertIs(win._profile_caption.get_next_sibling(), win._connection_expander)
        self.assertTrue(win._profile_caption.get_visible())
        self.assertFalse(win._connection_summary.get_visible())
        self.assertTrue(win._models_summary.get_visible())

        win._key_entry.set_text("typed-key")
        self.assertNotEqual(win._start_requirement(), KEY_REQUIRED)
        win._models_expander.set_expanded(True)
        self.assertEqual(win._models_summary.get_text(), "Not loaded")
        self.assertFalse(win._models_summary.get_visible())
        self.assertTrue(win._connection_summary.get_visible())

    def test_validation_clears_live_and_announces_once_when_focused(self) -> None:
        win = self.ready_window(mode="latency")
        win._base_entry.set_text("bad")
        self.assertTrue(win._connection_expander.get_expanded())
        focus = mock.patch.object(win._base_entry, "grab_focus")
        focused = focus.start()
        try:
            with mock.patch.object(win, "_announce_status") as announce:
                win._focus_requirement()
        finally:
            focus.stop()
        focused.assert_called_once()
        announce.assert_called_once_with(URL_ERROR)
        self.assertEqual(win._connection_status.get_text(), URL_ERROR)
        self.assertTrue(win._connection_status.get_visible())
        win._base_entry.set_text("https://first.test/v1")
        self.assertEqual(win._connection_status.get_text(), "")
        self.assertFalse(win._connection_status.get_visible())
        win._base_entry.set_text(" ")
        with mock.patch.object(win._base_entry, "grab_focus"), \
                mock.patch.object(win, "_announce_status") as announce:
            win._focus_requirement()
        announce.assert_called_once_with(URL_REQUIRED)
        self.assertEqual(win._connection_status.get_text(), URL_REQUIRED)
        self.assertTrue(win._connection_status.get_visible())
        win._base_entry.set_text("bad")
        self.assertEqual(win._connection_status.get_text(), URL_ERROR)
        win._base_entry.set_text("https://first.test/v1")
        self.assertEqual(win._connection_status.get_text(), "")
        for field in ("_fetching", "_queue_active"):
            with self.subTest(field=field):
                setattr(win, field, True)
                win._update_controls()
                self.assertFalse(win._start_button.get_sensitive())
                setattr(win, field, False)

    def test_single_profile_summary_omits_redundant_profile_name(self) -> None:
        profiles = make_profiles()
        _app, win = self.patched_window(FakeState(profiles[:1], LastConfig(profile_id=profiles[0].id, test_type="latency")))
        win._handle_keys_loaded(({}, None))
        win._refresh_connection_summary()
        self.assertNotIn("First", win._connection_summary.get_text())
        self.assertNotIn("Chat Completions", win._connection_summary.get_text())
        self.assertIn("https://first.test/v1", win._connection_summary.get_text())

    def test_unfetched_and_empty_discovery_focus_retry_fetch(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
            win._handle_keys_loaded(({}, None))
            win._test_type.set_selected(1)
            self.assertFalse(win._models_fetched)
            self.assertEqual(win._start_requirement(), FETCH_MODELS)
            with mock.patch.object(win._fetch_button, "grab_focus") as focus:
                win._focus_requirement()
            focus.assert_called_once()
            win._fetching = True
            win._handle_models_ok([DiscoveredModel(model) for model in []], win._discovery_scope())
            self.assertTrue(win._models_fetched)
            self.assertEqual(win._models_status.get_text(),
                "No models returned. Check the API address and API key, then try Fetch models again.")
            self.assertTrue(win._fetch_button.get_sensitive())
            self.assertEqual(win._start_requirement(), FETCH_MODELS)
            with mock.patch.object(win._fetch_button, "grab_focus") as focus:
                win._focus_requirement()
            focus.assert_called_once()
            win._handle_models_ok([DiscoveredModel(model) for model in ["only-model"]], win._discovery_scope())
            self.assertEqual(win._models_status.get_text(), "1 model found.")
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

    def test_scope_count_and_review_preserve_filter_hidden_selection(self) -> None:
        win = self.ready_window(mode="latency")
        names = [f"model-{letter}" for letter in "abcdef"]
        win._rebuild_models(names)
        self.assertEqual(win._models_count.get_text(), "6 shown · 0 selected")
        self.assertFalse(win._selected_expander.get_visible())
        for box in win._model_checkboxes:
            box.set_active(True)
        self.assertEqual(win._models_count.get_text(), "6 shown · 6 selected")
        self.assertFalse(win._models_count.has_css_class("dim-label"))
        win._search.set_text("model-f")
        win._apply_model_filter()
        self.assertEqual(win._models_count.get_text(), "1 shown · 6 selected · 5 selected hidden by filter")
        self.assertTrue(win._selected_expander.get_visible())
        self.assertFalse(win._selected_expander.get_expanded())
        self.assertEqual(win._selected_expander.get_label(), "Revie_w selected models (6)")
        self.assertFalse(win._selected_list.get_mapped())
        self.assertEqual(win._selected_list.get_text().splitlines(), names)
        self.assertTrue(win._selected_list.get_selectable())
        self.assertTrue(win._selected_list.get_wrap())
        self.assertEqual(win._checked_models(), names)
        self.assertIsNone(win._start_requirement())
        win._selected_expander.set_expanded(True)
        self.assertTrue(win._selected_list.get_visible())
        win._search.set_text("")
        win._apply_model_filter()
        win._clear_models_button.emit("clicked")
        self.assertFalse(win._selected_expander.get_visible())
        self.assertFalse(win._selected_expander.get_expanded())
        self.assertFalse(win._selected_list.get_mapped())
        self.assertEqual(win._selected_list.get_text(), "")

    def test_unfetched_models_collapse_and_hide_selected_review(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_expander.set_expanded(True)
        self.assertTrue(win._selected_list.get_visible())
        win._models_fetched = False
        win._update_model_count()
        self.assertFalse(win._selected_expander.get_visible())
        self.assertFalse(win._selected_expander.get_expanded())
        self.assertFalse(win._selected_list.get_mapped())
        self.assertEqual(win._selected_list.get_text(), "")

    def test_scope_count_formatter_covers_hidden_and_empty_selection(self) -> None:
        self.assertEqual(window._scope_count_text(0, 0, 0), "")
        self.assertEqual(window._scope_count_text(0, 6, 6), "6 selected hidden by filter")
        self.assertEqual(window._scope_count_text(1, 6, 5), "1 shown · 6 selected · 5 selected hidden by filter")
        self.assertEqual(window._scope_count_text(6, 6, 0), "6 shown · 6 selected")

    def test_selected_review_keyboard_traversal_skips_collapsed_text(self) -> None:
        win = self.ready_window(mode="latency")
        win._show_setup_step("models")
        review = win._selected_expander
        selected = win._selected_list
        win.present()
        self.pump_until(lambda: win.get_width() > 0 and review.get_visible(), "selected review allocation")
        self.assertFalse(review.get_expanded())
        self.assertFalse(selected.get_mapped())
        self.assertTrue(selected.get_focusable())
        self.assertTrue(review.grab_focus())
        win.emit("move-focus", Gtk.DirectionType.TAB_FORWARD)
        self.pump_until(lambda: win.get_focus() is not None and win.get_focus() is not review
                        and review not in self.ancestors(win.get_focus()), "focus leaving collapsed selected review")
        def advance_to_start():
            if win.get_focus() is win._start_button:
                return True
            win.emit("move-focus", Gtk.DirectionType.TAB_FORWARD)
            return win.get_focus() is win._start_button

        self.pump_until(advance_to_start, "keyboard traversal reaching Start")

        review.set_expanded(True)
        self.pump_until(selected.get_mapped, "expanded selected names allocation")
        self.assertTrue(selected.get_visible())
        self.assertTrue(selected.get_selectable())
        self.assertTrue(selected.get_focusable())
        self.assertTrue(review.grab_focus())
        win.emit("move-focus", Gtk.DirectionType.TAB_FORWARD)
        self.pump_until(lambda: win.get_focus() is selected, "expanded selected names keyboard focus")
        self.assertTrue(review.get_focusable())
        self.assertTrue(win._start_button.get_focusable())

        for transition in ("clear", "unfetched"):
            with self.subTest(transition=transition):
                if transition == "clear":
                    win._clear_models_button.emit("clicked")
                else:
                    win._models_fetched = False
                    win._update_model_count()
                self.assertFalse(review.get_visible())
                self.assertFalse(review.get_expanded())
                self.assertFalse(selected.get_visible())
                if transition == "clear":
                    win._model_checkboxes[0].set_active(True)
                else:
                    win._rebuild_models(["model-a"])
                self.assertTrue(review.get_visible())
                self.assertEqual(selected.get_text(), "model-a")
                review.set_expanded(True)
                self.pump_until(selected.get_mapped, f"selected review mapped after {transition}")
                self.assertTrue(selected.get_visible())
                self.assertTrue(review.grab_focus())
                win.emit("move-focus", Gtk.DirectionType.TAB_FORWARD)
                self.pump_until(lambda: win.get_focus() is selected,
                                f"reopened selected names keyboard focus after {transition}")



@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class BulkFilterTests(UITestCase):
    def test_bulk_actions_apply_only_to_visible_filtered_models(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
            win._handle_keys_loaded(({}, None))
            win._test_type.set_selected(1)
            win._rebuild_models(["alpha", "beta", "alphabet", "gamma"])
            self.assertEqual(win._models_count.get_text(), "4 shown · 0 selected")
            self.assertEqual(win._select_all_button.get_label(), "Select a_ll visible")
            self.assertEqual(win._clear_models_button.get_label(), "Clear _visible")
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
            self.assertEqual(win._models_count.get_text(), "2 shown · 1 selected · 1 selected hidden by filter")

            win._select_all_button.emit("clicked")
            self.assertEqual(win._checked_models(), ["alpha", "beta", "alphabet"])
            self.assertEqual(win._models_count.get_text(), "2 shown · 3 selected · 1 selected hidden by filter")
            self.assertEqual(win._start_hint.get_text(), "Selected: alpha, beta +1")

            win._clear_models_button.emit("clicked")
            self.assertEqual(win._checked_models(), ["beta"])
            self.assertEqual(win._models_count.get_text(), "2 shown · 1 selected · 1 selected hidden by filter")
            self.assertEqual(win._start_hint.get_text(), "Selected: beta")
            self.assertEqual(win._search.get_text(), "alpha")
            self.assertFalse(win._models_placeholder.get_visible())
            win.destroy()

    def test_zero_filter_matches_shows_hint_and_preserves_selection(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
            win._handle_keys_loaded(({}, None))
            win._test_type.set_selected(1)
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
            self.assertEqual(win._models_placeholder_label.get_text(), NO_MATCH)
            self.assertTrue(win._models_placeholder_label.get_wrap())
            self.assertTrue(win._clear_filter_button.get_visible())
            self.assertEqual(win._clear_filter_button.get_halign(), Gtk.Align.START)
            self.assertFalse(win._select_all_button.get_sensitive())
            self.assertFalse(win._clear_models_button.get_sensitive())
            self.assertEqual(win._checked_models(), ["beta"])
            self.assertEqual(win._models_count.get_text(), "1 selected hidden by filter")
            self.assertEqual(win._start_hint.get_text(), "Selected: beta")
            self.assertIsNone(win._start_requirement())
            self.assertEqual(win._selected_list.get_text(), "beta")

            win._select_all_button.emit("clicked")
            win._clear_models_button.emit("clicked")
            self.assertEqual(win._checked_models(), ["beta"])
            self.assertEqual(win._search.get_text(), "zzz")

            win._clear_filter_button.emit("clicked")
            self.pump_until(
                lambda: len(win._visible_checkboxes()) == 2, "cleared model filter"
            )
            self.assertEqual(win._search.get_text(), "")
            self.assertFalse(win._models_placeholder.get_visible())
            self.assertFalse(win._clear_filter_button.get_visible())
            self.assertEqual(len(win._visible_checkboxes()), 2)
            win.destroy()


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ForgetKeyTests(UITestCase):
    def test_forget_key_tracks_typed_and_stored_keys(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
            win._handle_keys_loaded(({}, None))
            profile = win._current_profile

            self.assertFalse(win._forget_button.get_sensitive())
            win._key_entry.set_text("typed")
            self.assertTrue(win._forget_button.get_sensitive())
            dialog_mock = mock.MagicMock()
            with mock.patch.object(window.Gtk, "AlertDialog", return_value=dialog_mock):
                win._forget_button.emit("clicked")
            dialog_mock.set_message.assert_called_once_with("Forget API key?")
            dialog_mock.set_detail.assert_called_once_with(
                "The key will be removed from this connection. "
                "You will need to enter it again to use it."
            )
            dialog_mock.set_buttons.assert_called_once_with(["Cancel", "Forget key"])
            dialog_mock.set_cancel_button.assert_called_once_with(0)
            dialog_mock.set_default_button.assert_called_once_with(0)
            dialog_mock.choose.assert_called_once()

            cancel = mock.Mock()
            cancel.choose_finish.return_value = 0
            win._on_forget_key_choice(cancel, None)
            self.assertEqual(win._key_entry.get_text(), "typed")
            self.assertEqual(win._key_status.get_text(), "Key entered. It will be saved when you leave this field.")

            forget = mock.Mock()
            forget.choose_finish.return_value = 1
            win._on_forget_key_choice(forget, None)
            self.assertEqual(win._key_entry.get_text(), "")
            self.assertFalse(win._forget_button.get_sensitive())
            self.assertEqual(win._key_status.get_text(), "No saved key. Required for fingerprint detection.")
            self.assertEqual(win._key_entry.get_property("placeholder-text"), "")

            win._keys[profile.id] = "stored"
            win._show_key_status()
            win._update_controls()
            self.assertTrue(win._forget_button.get_sensitive())
            self.assertEqual(win._key_status.get_text(), "Key stored securely.")
            self.assertEqual(win._key_entry.get_property("placeholder-text"), "")
            self.assertEqual(
                win._key_entry.get_tooltip_text(),
                "Stored key. Enter a new key to replace it.",
            )
            win._forget_button.emit("clicked")
            self.assertIn(profile.id, win._keys)
            win._on_forget_key_choice(forget, None)
            self.assertNotIn(profile.id, win._keys)
            self.assertFalse(win._forget_button.get_sensitive())
            self.assertEqual(win._key_entry.get_property("placeholder-text"), "")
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
            _app, win = self.make_window()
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
            _app, win = self.make_window()
            self.assertEqual(win._stack.get_page(win._stack.get_child_by_name("results")).get_title(), "Speed comparison results")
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
                    "Find out which model an endpoint likely uses by comparing its replies with the installed library.",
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
        self.assertEqual(win._results_waiting.get_valign(), Gtk.Align.CENTER)
        self.assertEqual(win._fp_waiting.get_valign(), Gtk.Align.START)
        self.assertEqual(
            win._results_content_stack.get_child_by_name("empty").get_valign(),
            Gtk.Align.CENTER,
        )
        self.assertEqual(win._stack.get_page(win._stack.get_child_by_name("results")).get_title(), "Speed comparison results")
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
            "Results appear as each model finishes. You can stop anytime and keep what has completed."))

        win._queue_active = False
        win._detection_results = [parsed()]
        win._rebuild_fingerprints()
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "content")
        self.assertEqual(win._stack.get_page(win._stack.get_child_by_name("fingerprints")).get_title(), "Fingerprint results")

        win._detection_results = []
        win._rebuild_fingerprints()
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "empty")
        self.assertEqual(win._stack.get_page(win._stack.get_child_by_name("fingerprints")).get_title(), "Fingerprint results")

    def test_status_widgets_live_outside_the_empty_content_stack(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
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
        self.assertTrue(dialog.replace_button.has_css_class("destructive-action"))
        error_color = win._theme_color("error_color")
        if error_color is not None:
            self.assertIn("button.destructive-action", win._selection_provider.to_string())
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

    def test_close_preserves_results(self) -> None:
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

        self.assertTrue(win._on_close_request(win))
        self.assertIsNotNone(win._close_review_dialog)
        self.assertIsNone(win._replacement_dialog)
        self.assertFalse(win._stop_event.is_set())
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
        self.assertEqual(win._speed_interpretation.get_text(), "No runs have finished yet. 5 runs planned.")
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


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class InterpretationTests(UITestCase):
    def test_calibrated_detection_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed()
        found, limits, next_step = win._detection_reading(result)
        self.assertEqual(found, "Found: round 1 produced a complete ranking.")
        self.assertNotIn("Bank-First", found)
        self.assertNotIn("75%", found)
        self.assertIn("Only 1 of 2 requested rounds produced a ranking.", limits)
        self.assertIn("Limits: this result covers only models in the fingerprint library.", limits)
        self.assertEqual(next_step, "Next: treat this as a lead, not proof of identity.")

    def test_table_labels_use_plain_language_and_keep_reports_canonical(self) -> None:
        win = self.ready_window(mode="fingerprints")
        content = win._fp_content_stack.get_child_by_name("content")
        self.assertIsNone(self.find_label(content, "Ranked rounds"))
        self.assertIsNone(self.find_label(content, "Evidence"))
        header_labels = [label.get_text() for label in self.descendants(content)
                         if isinstance(label, Gtk.Label)]
        for title in ("Model", "Rounds", "Latest match", "Result", "Match in library"):
            self.assertIn(title, header_labels)
        self.assertIsNone(self.find_label(content, "Rounds scored"))
        self.assertIsNone(self.find_label(content, "Evidence status"))
        win._capture_snapshot("fingerprints", "https://first.test/v1", ["selected-model"],
                              (("Rounds", 2),))
        win._detection_results = [parsed()]
        report = win._result_report("fingerprints")
        self.assertIn("Rounds scored: 1/2", report)
        self.assertIn("Evidence: Complete ranking", report)

    def test_round_scope_is_visible_in_row_and_status(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._detection_results = [parsed()]
        win._rebuild_fingerprints()
        grid = win._fp_list.get_row_at_index(0).get_child()
        self.assertEqual(grid.get_child_at(1, 0).get_text(), "1 of 2")
        self.assertEqual(grid.get_child_at(3, 0).get_text(), "Complete")
        self.assertTrue(grid.get_child_at(3, 0).get_wrap())
        self.assertEqual(grid.get_child_at(3, 0).get_ellipsize(), Pango.EllipsizeMode.NONE)
        header = win._fp_content_stack.get_child_by_name("content")
        self.assertIsNotNone(self.find_label(header, "Rounds"))

    def test_single_requested_round_omits_the_scored_fraction(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed(requested_rounds=1)
        self.assertEqual(result.evidence_status, "Complete ranking")
        self.assertEqual(win._evidence_label(result), "Complete")
        found, limits, next_step = win._detection_reading(result)
        self.assertEqual(found, "Found: round 1 produced a complete ranking.")
        self.assertEqual(next_step, "Next: treat this as a lead, not proof of identity.")
        self.assertNotIn("1 of 1 requested rounds", limits)

    def test_responses_detection_failure_offers_protocol_switch(self) -> None:
        win = self.ready_window(mode="fingerprints")
        hint = ("If this endpoint does not support Responses, change Protocol to "
                "Chat Completions in Setup, then choose Replace results and run.")
        for status, recovery in (
            (400, "Next: the service rejected the request. Review Protocol and the round "
                  "settings, then choose Replace results and run."),
            (404, "Next: the service did not find the request path. Check the Base URL and "
                  "Protocol in Setup, then choose Replace results and run."),
        ):
            round_ = scored_round()
            round_["samples"][0]["error"] = f"HTTP {status}"
            result = parsed([round_])
            for protocol in ("Responses", "Chat Completions"):
                with self.subTest(status=status, protocol=protocol):
                    win._capture_snapshot(
                        "fingerprints", "https://first.test/v1", ["model-a"], (("Protocol", protocol),)
                    )
                    found, limits, next_step = win._detection_reading(result)
                    self.assertEqual(next_step, recovery + (" " + hint if protocol == "Responses" else ""))

    def test_detection_recovery_uses_exact_http_statuses_and_precedence(self) -> None:
        win = self.ready_window(mode="fingerprints")
        authentication = (
            "Next: the service rejected the API key or its permissions. "
            "Check the key and access in Setup, then choose Replace results and run."
        )
        server_error = (
            "Next: the service reported a server error. Retry later; if it keeps failing, "
            "check the connection, then choose Replace results and run."
        )
        expected_by_status = {
            401: authentication,
            403: authentication,
            429: "Next: the service is limiting requests. Wait, then choose Replace results and run.",
            500: server_error,
            503: server_error,
            404: ("Next: the service did not find the request path. Check the Base URL and "
                  "Protocol in Setup, then choose Replace results and run."),
            400: ("Next: the service rejected the request. Review Protocol and the round "
                  "settings, then choose Replace results and run."),
            418: ("Next: the request failed. Review the errors in Technical details, then check the "
                  "endpoint and Protocol in Setup, then choose Replace results and run."),
        }
        for status, expected in expected_by_status.items():
            with self.subTest(status=status):
                result = parsed([no_score_round(1, f"HTTP {status}: provider failure")])
                self.assertEqual(win._detection_reading(result)[2], expected)
        for statuses, selected in (((429, 500, 401), 401),
                                   ((500, 429), 429),
                                   ((404, 500), 500),
                                   ((400, 404), 404),
                                   ((418, 400), 400),
                                   ((429, 403), 403)):
            with self.subTest(statuses=statuses):
                round_ = no_score_round(1, "connection reset")
                round_["samples"] = [{"error": f"HTTP {status}: denied"} for status in statuses]
                self.assertEqual(win._detection_reading(parsed([round_]))[2], expected_by_status[selected])

    def test_detection_recovery_ignores_arbitrary_http_prose(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._capture_snapshot(
            "fingerprints", "https://first.test/v1", ["model-a"], (("Protocol", "Responses"),)
        )
        for error in ("Unexpected HTTP 401", "Unexpected HTTP 403", "Unexpected HTTP 429",
                      "Unexpected HTTP 500", "Unexpected HTTP 404 error", "Unexpected HTTP 400 error",
                      "HTTP 4040: not a three-digit status", "connection timed out"):
            with self.subTest(error=error):
                round_ = scored_round(label="Partial sample ranking")
                round_["analysis"]["used_outputs"] = 1
                round_["samples"][0]["error"] = error
                found, limits, next_step = win._detection_reading(parsed([round_]))
                self.assertEqual(
                    next_step,
                    "Next: some detection work failed without a reported cause. Review What went wrong, "
                    "fix the cause, then choose Replace results and run.",
                )

    def test_partial_detection_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        round_ = scored_round(label="Partial sample ranking")
        round_["analysis"]["used_outputs"] = 1
        result = parsed([round_])
        self.assertEqual(result.evidence_status, "Partial ranking")
        found, limits, next_step = win._detection_reading(result)
        self.assertEqual(found, "Found: round 1 produced a ranking from some usable replies.")
        self.assertIn("Limits: this result covers only models in the fingerprint library.", limits)
        self.assertEqual(
            next_step,
            "Next: only 1 of 3 replies in that round were valid; review What went wrong or Technical details, "
            "then choose Replace results and run.",
        )
        self.assertIn("Only 1 of 2 requested rounds produced a ranking.", limits)
        round_["analysis"]["used_outputs"] = 2
        found, limits, next_step = win._detection_reading(parsed([round_]))
        self.assertEqual(
            next_step,
            "Next: only 2 of 3 replies in that round were valid; review What went wrong or Technical details, "
            "then choose Replace results and run.",
        )

    def test_stall_failure_offers_actionable_recovery(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([no_score_round(1, "Response stalled: no new data for 60s (chunk stall limit).")])
        self.assertEqual(
            win._detection_reading(result)[2],
            "Next: the endpoint stopped responding before the reply finished. Check the endpoint or raise "
            "Stop if no data arrives (s) in Setup, then choose Replace results and run.",
        )

    def test_not_a_model_reply_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([scored_round(label="Not like a language model reply")])
        found, limits, next_step = win._detection_reading(result)
        self.assertEqual(found, "Found: round 1 produced a ranking, but the replies did not look like normal language-model output.")
        self.assertTrue(limits.startswith("Limits: this result covers only models in the fingerprint library."))
        self.assertIn("Only 1 of 2 requested rounds produced a ranking.", limits)
        self.assertEqual(next_step, "Next: check the endpoint and Protocol in Setup, then choose Replace results and run.")

    def test_uncalibrated_interpretation_never_claims_confidence(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([scored_round(label="Uncalibrated ranking")])
        found, limits, next_step = win._detection_reading(result)
        self.assertEqual(found, "Found: round 1 produced a ranking without a percentage.")
        self.assertIn("Limits: this result covers only models in the fingerprint library.", limits)
        self.assertIn("Only 1 of 2 requested rounds produced a ranking.", limits)
        self.assertEqual(next_step, "Next: treat this as a lead only, not a probability.")
        self.assertNotIn("%", " ".join((found, limits, next_step)))

    def test_not_scored_interpretation(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([])
        self.assertEqual(result.evidence_status, "No ranking")
        found, limits, next_step = win._detection_reading(result)
        self.assertEqual(found, "Found: no candidate ranking in 0 of 2 requested rounds.")
        self.assertEqual(limits, "Limits: without a ranked round there is no fingerprint evidence for this model.")
        self.assertEqual(
            next_step,
            "Next: check the endpoint and Protocol, confirm the model returns usable replies, "
            "then choose Replace results and run. More rounds add another attempt at usable evidence; "
            "they do not confirm identity or combine into a stronger result.",
        )
        self.assertNotIn("with more rounds", next_step)

    def test_later_unscored_round_is_reported_without_losing_retained_evidence(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed([scored_round(1), no_score_round(2)])
        self.assertEqual(result.evidence_status, "Complete ranking")
        self.assertEqual(result.calibrated_probability, 0.75)
        found, limits, next_step = win._detection_reading(result)
        self.assertEqual(found, "Found: round 1 produced a complete ranking.")
        self.assertIn("Limits: this result covers only models in the fingerprint library.", limits)
        self.assertIn("Only 1 of 2 requested rounds produced a ranking.", limits)
        self.assertEqual(next_step, "Next: treat this as a lead, not proof of identity.")

    def test_cancelled_and_failed_evidence_is_appended(self) -> None:
        win = self.ready_window(mode="fingerprints")
        cancelled = parsed(cancelled=True)
        found, limits, next_step = win._detection_reading(cancelled)
        self.assertEqual(found, "Found: round 1 produced a complete ranking.")
        self.assertTrue(limits.startswith("Limits:"))
        cancelled_next = ("Next: detection was stopped and completed rounds are kept; choose Replace results "
                          "and run to finish the remaining rounds.")
        self.assertEqual(next_step, cancelled_next)
        win._capture_snapshot(
            "fingerprints", "https://first.test/v1", ["model-a"], (("Protocol", "Responses"),)
        )
        for rounds in ([], [scored_round(), no_score_round(2, "HTTP 401: denied")],
                       [no_score_round(1, "HTTP 404: missing path")],
                       [no_score_round(1, "connection reset")]):
            with self.subTest(rounds=rounds):
                found, limits, next_step = win._detection_reading(parsed(rounds, cancelled=True))
                self.assertEqual(next_step, cancelled_next)
                self.assertNotIn("%", " ".join((found, limits, next_step)))

        failed = parsed([no_score_round(1, "connection reset")])
        found, limits, next_step = win._detection_reading(failed)
        failed_text = " ".join((found, limits, next_step))
        self.assertEqual(failed.evidence_status, "No ranking")
        self.assertEqual(found, "Found: no candidate ranking in 0 of 2 requested rounds.")
        self.assertEqual(limits, "Limits: without a ranked round there is no fingerprint evidence for this model.")
        self.assertEqual(
            next_step,
            "Next: some detection work failed without a reported cause. Review What went wrong, "
            "fix the cause, then choose Replace results and run.",
        )
        self.assertEqual(failed_text.lower().count("what went wrong"), 1)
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
            "Detection failed. Completed evidence is kept below; review What went wrong, then choose Replace results and run.",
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
        self.assertIn("75%", win._fp_answer.get_text())
        self.assertNotIn("score 0.100", " ".join((win._fp_found.get_text(), win._fp_limits.get_text(), win._fp_next.get_text())))
        self.assertEqual(win._fp_probability_reason.get_text(), "")
        self.assertFalse(win._fp_probability_reason.get_visible())

        uncalibrated = self.render_detection(
            win, parsed([scored_round(label="Uncalibrated ranking")])
        )
        self.assertIn("score 0.100", uncalibrated)
        self.assertIn("raw probability 75.0%", uncalibrated)
        self.assertNotIn("%", " ".join((win._fp_answer.get_text(), win._fp_caveat.get_text(),
                                        win._fp_found.get_text(), win._fp_limits.get_text(),
                                        win._fp_next.get_text())))
        self.assertEqual(win._fp_probability_reason.get_text(),
                         "No percentage because the library could not calculate one from this round's scores.")
        self.assertTrue(win._fp_probability_reason.get_visible())

        round_ = scored_round(label="Partial sample ranking")
        round_["analysis"]["used_outputs"] = 1
        partial = self.render_detection(win, parsed([round_]))
        self.assertIn("score 0.100", partial)
        self.assertIn("raw probability 75.0%", partial)
        self.assertNotIn("%", " ".join((win._fp_answer.get_text(), win._fp_caveat.get_text(),
                                        win._fp_found.get_text(), win._fp_limits.get_text(),
                                        win._fp_next.get_text())))
        self.assertEqual(win._fp_probability_reason.get_text(),
                         "No percentage because only 1 of 3 replies in that round were valid.")
        self.assertTrue(win._fp_probability_reason.get_visible())

    def test_detection_interpretation_is_shown_once_above_raw_detail(self) -> None:
        win = self.ready_window(mode="fingerprints")
        result = parsed()
        detail = self.render_detection(win, result)
        found, limits, next_step = win._detection_reading(result)
        consistency = win._fp_consistency.get_text()
        self.assertEqual(win._fp_found.get_text(), found)
        self.assertEqual(consistency, win._cross_round_consistency(result))
        self.assertEqual(win._fp_limits.get_text(), limits)
        self.assertEqual(win._fp_next.get_text(), next_step)
        self.assertIn("Bank-First", detail)
        for text in (found, consistency, limits, next_step):
            self.assertNotIn(text, detail)
        self.assertNotIn(win._fp_technical, self.ancestors(win._fp_consistency))

    def test_failures_remain_visible_outside_collapsed_technical_details(self) -> None:
        win = self.ready_window(mode="fingerprints")
        round_ = scored_round()
        round_["samples"][0]["error"] = "response timed out"
        result = parsed([round_, no_score_round(2, "connection reset")], cancelled=True)
        detail = self.render_detection(win, result)
        self.assertFalse(win._fp_technical.get_expanded())
        self.assertIn("Fingerprint library:", detail)
        self.assertIn("Bank-First", detail)
        self.assertTrue(win._fp_problem_box.get_visible())
        self.assertEqual(win._fp_problem_heading.get_text(), "What went wrong")
        self.assertTrue(win._fp_failures.get_visible())
        self.assertIn("Detection was stopped; completed replies are kept.", win._fp_failures.get_text())
        self.assertIn("Some detection work failed without a reported cause.", win._fp_failures.get_text())
        self.assertNotIn("response timed out", win._fp_failures.get_text())
        self.assertNotIn("connection reset", win._fp_failures.get_text())
        self.assertNotIn("HTTP", win._fp_failures.get_text())
        self.assertIn("response timed out", detail)
        self.assertIn("connection reset", detail)
        self.assertNotIn(win._fp_technical, self.ancestors(win._fp_failures))
        self.assertIn(win._fp_finding_box, self.ancestors(win._fp_failures))
        for label in (win._fp_found, win._fp_consistency, win._fp_limits, win._fp_next):
            self.assertNotIn(win._fp_technical, self.ancestors(label))
            self.assertIn(label, self.descendants(win._fp_details_expander))

    def test_empty_failure_area_is_hidden(self) -> None:
        win = self.ready_window(mode="fingerprints")
        self.render_detection(win, parsed())
        self.assertEqual(win._fp_failures.get_text(), "")
        self.assertFalse(win._fp_failures.get_visible())
        self.assertFalse(win._fp_problem_box.get_visible())

    def test_probability_boundaries_and_malformed_values_stay_separate_from_evidence(self) -> None:
        win = self.ready_window(mode="fingerprints")
        for probability, status, displayed in (
            (0.0, "Complete", "0%"),
            (1.0, "Complete", "100%"),
            (None, "Uncalibrated", window.DASH),
            ("invalid", "Uncalibrated", window.DASH),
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
                    self.assertEqual(win._fp_answer.get_text(), "Possible match: Bank-First")
                    self.assertEqual(win._fp_probability_reason.get_text(),
                                     "No percentage because the library could not calculate one from this round's scores.")
                    self.assertTrue(win._fp_probability_reason.get_visible())
                else:
                    self.assertEqual(
                        win._fp_answer.get_text(),
                        f"Likely Bank-First — {displayed} within the installed library",
                    )
                    self.assertEqual(win._fp_probability_reason.get_text(), "")
                    self.assertFalse(win._fp_probability_reason.get_visible())
                    self.assertIn("Within the installed library only", win._fp_caveat.get_text())

    def test_speed_interpretations_cover_zero_attempts_failures_and_success(self) -> None:
        win = self.ready_window(mode="latency")
        win._speed_runs = 1
        win._selected_models = ["model-a"]
        win._records = []
        win._rebuild_results()
        win._render_detail("model-a")
        self.assertEqual(
            win._speed_interpretation.get_text(),
            "No runs have finished yet. 1 run planned.",
        )

        win._records = [
            RunRecord("model-a", 1, stream_result(status="error", error="HTTP 500", http_status=500))
        ]
        win._rebuild_results()
        win._render_detail("model-a")
        self.assertEqual(
            win._speed_interpretation.get_text(),
            "The run failed. Next: the service reported a server error. Retry later; if it keeps failing, "
            "check the connection, then choose Replace results and run.",
        )
        self.assertEqual(
            win._detail_label.get_text(),
            "Run 1: failed — the service reported a server error. Took 0.5 s.",
        )
        self.assertNotIn("HTTP 500", win._detail_label.get_text())
        self.assertIn("HTTP 500", win._speed_technical_label.get_text())
        self.assertIn("error: HTTP 500", win._speed_technical_label.get_text())

        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        win._render_detail("model-a")
        interpretation = win._speed_interpretation.get_text()
        self.assertEqual(
            interpretation,
            "The run worked. Typical start: 0.10 s; total time: 0.5 s; "
            "answer speed: about 6 pieces/s. Speed does not measure answer quality.",
        )
        self.assertNotIn(interpretation, win._detail_label.get_text())
        self.assertEqual(
            win._detail_label.get_text(),
            "Run 1: worked — started answering after 0.10 s; finished in 0.5 s.",
        )
        self.assertIn("response: Hello", win._speed_technical_label.get_text())

    def test_speed_overview_names_fastest_tie_failure_and_empty_states(self) -> None:
        win = self.ready_window(mode="latency")
        win._speed_runs = 1
        win._selected_models = ["model-a", "model-b", "model-c"]
        win._records = [
            RunRecord("model-a", 1, replace(stream_result(), total_ms=900.0)),
            RunRecord("model-b", 1, replace(stream_result(), total_ms=300.0)),
            RunRecord("model-c", 1, replace(stream_result(), total_ms=300.0)),
        ]
        win._rebuild_results()
        self.assertEqual(
            win._speed_overview.get_text(),
            "Fastest to start: model-a (0.10 s).\nFastest to finish: model-b (0.3 s).",
        )
        expander = win._speed_detail_expander
        self.assertTrue(expander.get_visible())
        self.assertFalse(expander.get_expanded())
        self.assertEqual(expander.get_label(), "Details for model-a")
        self.assertTrue(win._result_rows["model-a"].get_child().get_child_at(2, 0).has_css_class("heading"))
        self.assertEqual(
            win._result_rows["model-a"].get_child().get_child_at(2, 0).get_tooltip_text(),
            "Fastest starter: lowest typical time to start answering among models with successful runs.",
        )
        self.assertFalse(win._result_rows["model-b"].get_child().get_child_at(2, 0).has_css_class("heading"))
        self.assertFalse(win._result_rows["model-c"].get_child().get_child_at(2, 0).has_css_class("heading"))
        self.assertFalse(win._result_rows["model-a"].get_child().get_child_at(3, 0).has_css_class("heading"))
        self.assertTrue(win._result_rows["model-b"].get_child().get_child_at(3, 0).has_css_class("heading"))
        self.assertFalse(win._result_rows["model-c"].get_child().get_child_at(3, 0).has_css_class("heading"))
        expander.set_expanded(True)
        win._speed_run_details.set_expanded(True)
        win._results_list.select_row(win._result_rows["model-b"])
        self.assertTrue(expander.get_expanded())
        self.assertEqual(expander.get_label(), "Details for model-b")
        self.assertTrue(win._speed_run_details.get_expanded())
        self.assertTrue(win._speed_run_details.get_visible())
        win._results_list.select_row(win._result_rows["model-a"])

        win._selected_models = ["model-a", "model-b"]
        win._records = [
            RunRecord("model-a", 1, replace(stream_result(), total_ms=500.0)),
            RunRecord("model-b", 1, stream_result("error", error="HTTP 500", http_status=500)),
        ]
        win._rebuild_results()
        self.assertEqual(
            win._speed_overview.get_text(),
            "Fastest to start: model-a (0.10 s).\nFastest to finish: model-a (0.5 s).\n"
            "Needs attention: model-b — the run failed.",
        )

        win._selected_models = ["model-a"]
        win._records = [
            RunRecord("model-a", 1, stream_result("error", error="HTTP 429", http_status=429)),
        ]
        win._rebuild_results()
        self.assertEqual(
            win._speed_overview.get_text(),
            "No model finished successfully.\nNeeds attention: model-a — the run failed.",
        )

        win._records = []
        win._rebuild_results()
        self.assertEqual(win._speed_overview.get_text(), "No model finished successfully.")
        self.assertFalse(win._speed_run_details.get_visible())
        self.assertFalse(win._speed_run_details.get_expanded())
        self.assertTrue(win._speed_detail_expander.get_visible())
        self.assertEqual(win._speed_detail_expander.get_label(), "Details for model-a")

        win._selected_models = ["model-a", "model-b"]
        win._speed_runs = 5
        win._records = [
            RunRecord("model-a", 1, stream_result()),
            RunRecord("model-a", 2, stream_result("error", error="HTTP 500", http_status=500)),
        ]
        win._rebuild_results()
        self.assertEqual(
            win._speed_overview.get_text(),
            "Fastest to start: model-a (0.10 s).\nFastest to finish: model-a (0.5 s).\n"
            "Needs attention: model-a — 1 of 5 runs worked; 1 failed; 3 not run; "
            "model-b — not run.",
        )
        self.assertTrue(win._speed_detail_expander.get_visible())
        self.assertTrue(win._speed_run_details.get_visible())
        row = win._result_rows["model-a"]
        self.assertEqual(row.get_child().get_child_at(1, 0).get_text(), "1 of 5 worked")
        self.assertEqual(row.get_child().get_child_at(1, 0).get_tooltip_text(),
                         "1 of 5 runs worked; 1 failed; 3 not run.")
        row = win._result_rows["model-b"]
        self.assertEqual(row.get_child().get_child_at(1, 0).get_text(), "Not run")
        self.assertEqual(row.get_child().get_child_at(1, 0).get_tooltip_text(), "Not run.")

        win._records = []
        win._selected_models = []
        win._rebuild_results()
        self.assertEqual(win._speed_overview.get_text(), "")
        self.assertFalse(win._speed_detail_expander.get_visible())
        self.assertFalse(win._speed_detail_expander.get_expanded())
        self.assertEqual(win._speed_detail_expander.get_label(), "Model details")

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
                "Chat Completions in Setup, then choose Replace results and run.")
        win._capture_snapshot(
            "latency", "https://first.test/v1", ["model-a"], (("Protocol", "Responses"),)
        )
        win._render_detail("model-a")
        self.assertIn(hint, win._speed_interpretation.get_text())
        self.assertIn("Responses", win._provenance["latency"][0].get_text())
        self.assertEqual(win._provenance["latency"][0].get_text(), "Original test: First · Responses")

        win._capture_snapshot(
            "latency", "https://first.test/v1", ["model-a"], (("Protocol", "Chat Completions"),)
        )
        win._render_detail("model-a")
        self.assertNotIn(hint, win._speed_interpretation.get_text())
        self.assertNotIn("Chat Completions", win._provenance["latency"][0].get_text())
        self.assertEqual(win._provenance["latency"][0].get_text(), "Original test: First")

    def test_selection_clearing_clears_both_interpretations(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a"]
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._rebuild_results()
        win._render_detail("model-a")
        self.assertTrue(win._speed_interpretation.get_text())
        win._on_result_selected(win._results_list, None)
        self.assertEqual(win._speed_interpretation.get_text(), "")
        self.assertEqual(win._speed_detail_expander.get_label(), "Model details")

        win._detection_results = [parsed()]
        win._rebuild_fingerprints()
        win._on_detection_selected(win._fp_list, win._fp_list.get_row_at_index(0))
        labels = (win._fp_model, win._fp_answer, win._fp_caveat, win._fp_probability_reason,
                  win._fp_found, win._fp_consistency, win._fp_limits, win._fp_next,
                  win._fp_failures)
        self.assertEqual(win._fp_model.get_text(), "Model: selected-model")
        for label in (win._fp_model, win._fp_answer, win._fp_caveat, win._fp_found,
                      win._fp_consistency, win._fp_limits, win._fp_next):
            self.assertTrue(label.get_text())
        self.assertEqual(win._fp_probability_reason.get_text(), "")
        self.assertEqual(win._fp_failures.get_text(), "")
        self.assertTrue(self.buffer_text(win._fp_detail_buffer))
        win._on_detection_selected(win._fp_list, None)
        for label in labels:
            self.assertEqual(label.get_text(), "")
        self.assertEqual(self.buffer_text(win._fp_detail_buffer), "")
        self.assertFalse(win._fp_problem_box.get_visible())
        self.assertFalse(win._fp_finding_box.get_visible())
        self.render_detection(win, parsed())
        win._detection_results = []
        win._rebuild_fingerprints()
        for label in labels:
            self.assertEqual(label.get_text(), "")
        self.assertEqual(self.buffer_text(win._fp_detail_buffer), "")
        self.assertFalse(win._fp_problem_box.get_visible())
        self.assertFalse(win._fp_finding_box.get_visible())


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ProgressAndStatusTests(UITestCase):
    def test_speed_auth_failure_keeps_next_model_running(self) -> None:
        for status in (401, 403):
            with self.subTest(status=status):
                win = self.ready_window(mode="latency")
                win._runs_spin.set_value(1)
                calls: list[str] = []

                def measure(client: window.httpx.Client, *, model: str, **_kwargs: object) -> StreamResult:
                    calls.append(model)
                    return (stream_result("error", error=f"HTTP {status}: denied", http_status=status)
                            if model == "model-a" else stream_result())

                with mock.patch.object(window, "measure_stream", measure):
                    win._start_button.emit("clicked")
                    self.pump_until(lambda: not win._queue_active, "speed queue completion")

                self.assertEqual(calls, ["model-a", "model-b"])
                self.assertEqual([record.model for record in win._records], calls)
                self.assertEqual([record.result.status for record in win._records], ["error", "ok"])
                self.assertFalse(win._queue_active)
                self.assertFalse(win._progress.get_visible())
                self.assertEqual(win._progress.get_fraction(), 1.0)
                self.assertEqual(
                    win._run_status.get_text(),
                    "Finished: 1 of 2 runs worked. Select a model to review its results.",
                )
                self.assertEqual(
                    win._queue_disclosures["latency"].get_label_widget().get_text(),
                    "Queue history — 1 finished · 1 failed",
                )
                for index, model in enumerate(calls):
                    row = win._results_list.get_row_at_index(index)
                    self.assertEqual(row.model_name, model)
                    win._results_list.select_row(row)
                    win._on_result_selected(win._results_list, row)
                    self.assertIn(model, win._speed_finding_heading.get_text())
                    if index == 0:
                        self.assertIn(f"HTTP {status}", win._speed_technical_label.get_text())
                        self.assertNotIn(f"HTTP {status}", win._detail_label.get_text())
                        self.assertIn("the service rejected the API key or its permissions",
                                      win._detail_label.get_text())
                        self.assertIn("Check the key and access", win._speed_interpretation.get_text())
                        self.assertIn("Replace results and run", win._speed_interpretation.get_text())
                    else:
                        self.assertIn("The run worked.", win._speed_interpretation.get_text())
                        self.assertIn("Typical start: 0.10 s",
                                      win._speed_interpretation.get_text())
                        self.assertIn("response: Hello", win._speed_technical_label.get_text())
                        self.assertNotIn("response: Hello", win._detail_label.get_text())

    def test_detection_auth_failure_keeps_next_model_running(self) -> None:
        for status in (401, 403):
            with self.subTest(status=status):
                win = self.ready_window(mode="fingerprints")
                win._rounds_spin.set_value(2)
                calls: list[str] = []

                def detect(session: window.FingerprintSession, model: str) -> ModelDetection:
                    calls.append(model)
                    report = (parsed([{"index": 1, "samples": [{"error": f"HTTP {status}: denied"}]}])
                              if model == "model-a" else parsed())
                    return replace(report, model=model)

                with mock.patch.object(window.FingerprintSession, "_run_detector", detect):
                    win._start_button.emit("clicked")
                    self.pump_until(lambda: not win._queue_active, "detection queue completion")

                self.assertEqual(calls, ["model-a", "model-b"])
                self.assertEqual([result.model for result in win._detection_results], calls)
                self.assertEqual(win._detection_results[0].http_statuses, frozenset({status}))
                self.assertEqual(win._detection_results[1].scored_rounds, 1)
                self.assertFalse(win._queue_active)
                self.assertFalse(win._fp_progress.get_visible())
                self.assertEqual(win._fp_progress.get_fraction(), 1.0)
                self.assertEqual(
                    win._fp_status.get_text(),
                    "Finished: 2 models · 1 finished with errors.",
                )
                self.assertEqual(
                    win._queue_disclosures["fingerprints"].get_label_widget().get_text(),
                    "Queue history — 1 finished · 1 finished with errors",
                )
                self.assertEqual(
                    win._waiting_rows["fingerprints"]["model-a"].get_child().get_last_child().get_text(),
                    "Finished with errors · 0 of 2 rounds ranked · "
                    "The service rejected the API key or its permissions.",
                )
                self.assertEqual(
                    win._waiting_rows["fingerprints"]["model-b"].get_child().get_last_child().get_text(),
                    "Finished · 1 of 2 rounds ranked.",
                )
                for index, model in enumerate(calls):
                    row = win._fp_list.get_row_at_index(index)
                    self.assertEqual(row.model_name, model)
                    win._fp_list.select_row(row)
                    win._on_detection_selected(win._fp_list, row)
                    if index == 0:
                        self.assertEqual(win._fp_model.get_text(), "Model: model-a")
                        self.assertEqual(win._fp_answer.get_text(), "No result this time")
                        self.assertIn("The service rejected the API key or its permissions",
                                      win._fp_failures.get_text())
                        self.assertTrue(win._fp_failures.get_visible())
                        self.assertIn("Check the key and access", win._fp_caveat.get_text())
                        self.assertNotIn("Completed evidence is kept", win._fp_caveat.get_text())
                        self.assertEqual(win._fp_next.get_text(), "")
                        self.assertFalse(win._fp_next.get_visible())
                        self.assertNotIn(f"HTTP {status}", win._fp_answer.get_text())
                        self.assertNotIn(f"HTTP {status}", win._fp_failures.get_text())
                        self.assertIn(f"HTTP {status}: denied", self.buffer_text(win._fp_detail_buffer))
                    else:
                        self.assertIn("Likely Bank-First — 75% within the installed library",
                                      win._fp_answer.get_text())
                        self.assertIn("round 1 produced a complete ranking", win._fp_found.get_text())
                        self.assertIn("score", self.buffer_text(win._fp_detail_buffer))
                        self.assertFalse(win._fp_failures.get_visible())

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
            "Finished: 1 of 1 run worked. Select a model to review its results.",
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
        win._handle_queue_error("boom")
        self.assertEqual(
            win._run_status.get_text(),
            "Speed comparison failed: boom. Completed results are kept below; try again when the connection is stable.",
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
            "Stopped. Completed results are kept below.",
        )
        self.assertEqual(win._detection_results, [result])
        self.assertFalse(win._fp_progress.get_visible())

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
        self.assertEqual(win._fp_status.get_text(), "Starting fingerprint detection…")
        self.assertEqual(win._fp_progress.get_text(), "0 of 2 models finished")
        self.assertEqual(win._fp_progress_count.get_text(), "0 of 2 models finished")
        self.assertTrue(win._fp_progress_count.get_visible())
        self.assertFalse(win._fp_progress.get_show_text())

        win._handle_detection_progress(
            DetectionProgress(
                "model_started", model="selected-model", rounds=1, completed=0, total=2
            )
        )
        self.assertEqual(win._fp_progress.get_fraction(), 0.0)
        self.assertEqual(win._fp_progress.get_text(), "0 of 2 models finished")
        self.assertIn("selected-model", win._fp_status.get_text())
        self.assertIn("starting", win._fp_status.get_text())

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
        self.assertEqual(win._fp_progress.get_text(), "1 of 2 models finished")
        self.assertIn("1 of 2 rounds ranked", win._fp_status.get_text())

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
        self.assertEqual(win._fp_progress.get_text(), "1 of 2 models finished")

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
        self.assertIs(disclosure.get_parent(), win._fp_queue_slot)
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
        self.assertEqual(states["model-a"], "Running · starting")
        self.assertEqual(win._fp_progress.get_text(), "0 of 2 models finished")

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
        self.assertEqual(states["model-a"], "Finished · 1 of 2 rounds ranked.")
        self.assertEqual(win._fp_progress.get_text(), "1 of 2 models finished")
        self.assertEqual(
            win._fp_content_stack.get_visible_child_name(), "content"
        )
        self.assertIs(disclosure.get_child(), scroll)
        self.assertIs(disclosure.get_parent(), win._fp_queue_slot)
        self.assertIsNone(disclosure.get_next_sibling())
        self.assertIs(win._result_contents["fingerprints"].get_first_child(), win._fp_finding_box)
        self.assertTrue(disclosure.get_visible())

        win._handle_detection_progress(
            DetectionProgress(
                "model_started", model="model-b", rounds=2, completed=1, total=2
            )
        )
        self.assertEqual(states["model-b"], "Running · starting")
        with self.accessible_calls() as calls:
            win._handle_detection_progress(
                DetectionProgress("queue_done", reason="stopped", completed=1, total=2)
            )
        self.assertEqual(states["model-a"], "Finished · 1 of 2 rounds ranked.")
        self.assertEqual(states["model-b"], "Stopped · no result returned.")
        self.assertFalse(win._fp_progress.get_visible())
        self.assertFalse(win._queue_active)
        self.assertIs(disclosure.get_child(), scroll)
        self.assertIs(disclosure.get_parent(), win._fp_queue_slot)
        self.assertIsNone(disclosure.get_next_sibling())
        self.assertFalse(disclosure.get_expanded())
        summary = "Queue history — 1 finished · 1 stopped"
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
            "Finished with errors · 0 of 2 rounds ranked · Some detection work failed without a reported cause.",
        )
        with self.accessible_calls() as calls:
            win._handle_detection_progress(
                DetectionProgress("queue_done", reason="error", completed=1, total=1)
            )
        summary = "Queue history — 1 finished with errors"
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
            "Stopped · 0 of 2 rounds ranked.",
        )
        win._handle_detection_progress(
            DetectionProgress("queue_done", reason="stopped", completed=1, total=1)
        )
        self.assertEqual(
            disclosure.get_label_widget().get_text(),
            "Queue history — 1 stopped",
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
        summary = "Queue history — 1 stopped (1 with errors)"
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
        self.assertEqual(states["model-a"], "Stopped · no result returned.")
        self.assertEqual(states["model-b"], "Not run")
        self.assertEqual(win._fp_content_stack.get_visible_child_name(), "waiting")
        waiting = win._fp_content_stack.get_child_by_name("waiting")
        self.assertIsNotNone(self.find_label(waiting, "No results finished"))
        self.assertIsNone(self.find_label(waiting, "Waiting for the first result"))
        self.assertIsNotNone(
            self.find_label(
                waiting,
                "Review each model in Queue history above, or return to Setup to try again.",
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
            DetectionProgress("queue_done", reason="error", message="boom", completed=0, total=1)
        )
        self.assertEqual(
            win._waiting_states["fingerprints"]["model-c"],
            "Finished with errors · no result returned.",
        )
        self.assertEqual(
            win._fp_status.get_text(),
            "Detection failed. Completed evidence is kept below; review What went wrong, then choose Replace results and run.",
        )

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
        self.assertIs(disclosure.get_prev_sibling(), win._speed_queue_separator)
        self.assertTrue(win._speed_queue_separator.get_visible())
        self.assertIsNone(disclosure.get_next_sibling())
        self.assertIs(win._result_contents["latency"].get_first_child(), win._speed_overview)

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
            win._waiting_states["latency"]["model-a"], "All 2 runs worked."
        )
        self.assertEqual(win._waiting_states["latency"]["model-b"], "Not run")
        self.assertFalse(win._progress.get_visible())
        self.assertIs(disclosure.get_child(), scroll)
        self.assertIs(disclosure.get_parent(), win._result_contents["latency"])
        self.assertFalse(disclosure.get_expanded())
        summary = "Queue history — 1 finished · 1 not run"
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
        self.assertEqual(states["model-a"], "Stopped: 1 of 3 runs worked; 2 not run.")
        self.assertEqual(states["model-b"], "Stopped before a result was recorded.")
        self.assertEqual(states["model-c"], "Not run")
        self.assertEqual(
            win._queue_disclosures["latency"].get_label_widget().get_text(),
            "Queue history — 2 stopped · 1 not run",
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
        self.assertEqual(states["model-a"], "The run worked.")
        self.assertEqual(states["model-b"], "The run failed.")
        self.assertEqual(states["model-c"], "Stopped before a result was recorded.")
        self.assertEqual(states["model-d"], "Not run")
        self.assertEqual(
            win._queue_disclosures["latency"].get_label_widget().get_text(),
            "Queue history — 1 finished · 1 failed · 1 stopped · 1 not run",
        )

    def test_speed_queue_summarizes_partial_and_error_outcomes(self) -> None:
        win = self.ready_window(mode="latency", prompt="Ready")
        win._speed_runs = 3
        win._selected_models = ["model-a", "model-b", "model-c"]
        win._queue_active = True
        win._reset_waiting_queue("latency", ["model-a", "model-b", "model-c"])
        win._records = [
            RunRecord("model-a", 1, stream_result()),
            RunRecord("model-a", 2, stream_result("error", error="HTTP 500", http_status=500)),
            RunRecord("model-b", 1, stream_result("error", error="HTTP 503", http_status=503)),
        ]
        for model in ("model-a", "model-b", "model-c"):
            win._update_waiting_model("latency", model, "Running run 1 of 3")
        win._finish_waiting_queue("latency", "stopped")
        states = win._waiting_states["latency"]
        self.assertEqual(states["model-a"], "Stopped: 1 of 3 runs worked; 1 failed; 1 not run.")
        self.assertEqual(states["model-b"], "Stopped: 0 of 3 runs worked; 1 failed; 2 not run.")
        self.assertEqual(states["model-c"], "Stopped before a result was recorded.")
        self.assertEqual(
            win._queue_disclosures["latency"].get_label_widget().get_text(),
            "Queue history — 3 stopped (2 with failed runs)",
        )

        win._reset_waiting_queue("latency", ["model-a", "model-b"])
        win._speed_runs = 2
        win._records = [
            RunRecord("model-a", 1, stream_result()),
            RunRecord("model-a", 2, stream_result("error", error="HTTP 500", http_status=500)),
            RunRecord("model-b", 1, stream_result()),
            RunRecord("model-b", 2, stream_result()),
        ]
        for model in ("model-a", "model-b"):
            win._update_waiting_model("latency", model, "Finished run 2 of 2")
        win._finish_waiting_queue("latency", "completed")
        states = win._waiting_states["latency"]
        self.assertEqual(states["model-a"], "1 of 2 runs worked; 1 failed.")
        self.assertEqual(states["model-b"], "All 2 runs worked.")
        self.assertEqual(
            win._queue_disclosures["latency"].get_label_widget().get_text(),
            "Queue history — 1 finished · 1 finished with failed runs",
        )

        win._reset_waiting_queue("latency", ["model-a"])
        win._speed_runs = 1
        win._records = []
        win._update_waiting_model("latency", "model-a", "Running run 1 of 1")
        win._finish_waiting_queue("latency", "error")
        self.assertEqual(
            win._waiting_states["latency"]["model-a"],
            "Error before a result was recorded.",
        )
        self.assertEqual(
            win._queue_disclosures["latency"].get_label_widget().get_text(),
            "Queue history — 1 stopped after a failed run",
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
            "Finished: 0 of 0 runs worked. Select a model to review its results.",
            Gtk.AccessibleAnnouncementPriority.MEDIUM,
        )


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class LayoutAndAccessibilityTests(UITestCase):
    def test_setup_footer_and_task_chooser_layout(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
            self.assertEqual(win.get_default_size(), (1000, 760))
            page = self.scroll_child(win._setup_scroller)
            first = page.get_first_child()
            self.assertIs(first, win._test_type.get_parent())
            self.assertIs(first.get_next_sibling(), win._mode_hint)
            self.assertIs(win._mode_hint.get_next_sibling(), win._profile_caption)
            self.assertIs(win._profile_caption.get_next_sibling(), win._connection_expander)
            self.assertIs(win._connection_expander.get_next_sibling(), win._models_expander)
            self.assertIs(win._models_expander.get_next_sibling(), win._start_expander)
            self.assertIsNone(win._start_expander.get_next_sibling())
            self.assertNotIn(win._profile_dropdown, self.descendants(win._advanced_connection.get_child()))
            self.assertIsNotNone(self.find_label(win._connection_expander, "1. Connection"))
            self.assertIsNotNone(self.find_label(win._models_expander, "2. Models"))
            self.assertIsNotNone(self.find_label(win._start_expander, "3. Start"))
            start_content = win._start_expander.get_child()
            self.assertIs(win._test_stack.get_parent(), start_content)
            start_descendants = self.descendants(start_content)
            self.assertIn(win._prompt_view, start_descendants)
            self.assertIn(win._fp_settings_help, start_descendants)
            self.assertFalse(win._advanced_connection.get_expanded())
            connection_content = self.descendants(win._connection_expander.get_child())
            self.assertIn(win._profile_dropdown, connection_content)
            self.assertIn(win._new_button, connection_content)
            self.assertIn(win._delete_button, connection_content)
            self.assertIn(win._base_entry, connection_content)
            self.assertIn(win._key_entry, connection_content)
            win._advanced_connection.set_expanded(True)
            advanced_content = self.descendants(win._advanced_connection.get_child())
            self.assertIsNotNone(self.find_label(win._advanced_connection, "Connection name"))
            self.assertIsNotNone(self.find_label(win._advanced_connection, "Protocol"))
            self.assertIn(win._name_entry, advanced_content)
            self.assertIn(win._protocol_dropdown, advanced_content)
            self.assertIn(win._protocol_help, advanced_content)
            self.assertNotIn(win._profile_dropdown, advanced_content)
            win._advanced_connection.set_expanded(False)
            self.assertFalse(win._test_stack.get_vhomogeneous())
            pages = win._stack.get_pages()
            self.assertEqual([pages.get_item(index).get_name() for index in range(pages.get_n_items())],
                             ["setup", "fingerprints", "results"])
            self.assertNotIn(win._setup_scroller, list(self.ancestors(win._start_button)))
            self.assertNotIn(win._setup_scroller, list(self.ancestors(win._start_hint)))
            self.assertIs(
                win._start_button.get_parent().get_parent(),
                win._setup_scroller.get_parent(),
            )
            self.assertIs(win._start_hint.get_parent(), win._start_button.get_parent())
            win.destroy()

    def test_connection_field_labels_align_across_grids(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
            win._connection_expander.set_expanded(True)
            win._advanced_connection.set_expanded(True)
            win.present()
            labels = [
                self.find_label(win._connection_expander, text)
                for text in ("Saved connection", "API address", "API key", "Connection name", "Protocol")
            ]
            self.assertTrue(all(labels))
            self.pump_until(
                lambda: all(label.get_width() > 0 for label in labels),
                "connection labels allocated",
            )
            widths = [label.get_width() for label in labels]
            self.assertEqual(len(set(widths)), 1)

            def left_x(widget):
                found, bounds = widget.compute_bounds(win)
                self.assertTrue(found)
                return bounds.get_x()

            xs = [
                left_x(widget)
                for widget in (
                    win._profile_dropdown,
                    win._base_entry,
                    win._key_entry,
                    win._name_entry,
                    win._protocol_dropdown,
                )
            ]
            self.assertLessEqual(max(xs) - min(xs), 1.0)
            win.destroy()

    def test_models_list_grows_and_start_footer_is_inline(self) -> None:
        win = self.ready_window()
        self.assertEqual(win._models_scroll.get_min_content_height(), 96)
        self.assertEqual(win._models_scroll.get_max_content_height(), 280)
        self.assertEqual(win._models_scroll.get_policy(), (Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC))
        self.assertFalse(win._models_scroll.get_overlay_scrolling())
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
        self.assertLess(sections.index(win._models_expander), sections.index(win._start_expander))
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
            "Paste the address you were given, for example https://api.example.com/v1.",
        )
        self.assertEqual(
            win._protocol_help.get_text(),
            "Most connections use Chat Completions. Change this only if you were told the endpoint needs Responses.",
        )

    def test_result_panes_fit_row_counts(self) -> None:
        win = self.ready_window()
        for count in (0, 1, 2, 5):
            with self.subTest(count=count):
                models = [f"model-{index}" for index in range(count)]
                win._selected_models = models
                win._records = [RunRecord(model, 1, stream_result()) for model in models]
                win._rebuild_results()
                pane = win._result_panes_by_mode["latency"]
                header_height = pane.header_scroll.get_min_content_height()
                table_height = pane.results_scroll.get_min_content_height()
                self.assertGreater(header_height, 0)
                self.assertEqual(table_height == 0, count == 0)
                self.assertGreaterEqual(pane.get_position(), header_height + table_height)
        self.assertEqual(set(win._result_panes_by_mode), {"latency"})


    def test_speed_reading_area_shares_one_scroller(self) -> None:
        win = self.ready_window()
        scroller = win._speed_reading_scroll
        self.assertEqual(scroller.get_policy(), (Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC))
        self.assertFalse(scroller.get_vexpand())
        self.assertEqual(scroller.get_min_content_height(), 0)
        self.assertFalse(scroller.get_has_frame())
        self.assertFalse(scroller.get_overlay_scrolling())
        self.assertTrue(scroller.get_propagate_natural_height())
        self.assertEqual(scroller.get_max_content_height(), 240)
        reading = self.scroll_child(scroller)
        content = win._results_content_stack.get_child_by_name("content")
        self.assertIs(content.get_first_child(), win._speed_overview)
        self.assertIs(win._speed_overview.get_next_sibling(), win._speed_table_note)
        self.assertIn("heading", win._speed_overview.get_css_classes())
        self.assertEqual(win._speed_overview.get_xalign(), 0.0)
        self.assertTrue(win._speed_overview.get_wrap())
        self.assertFalse(win._speed_overview.get_selectable())
        self.assertFalse(win._speed_overview.get_focusable())
        self.assertEqual(
            win._speed_table_note.get_text(),
            "Lower time is faster; higher answer speed is faster. Measured on this computer; "
            "includes network delays. — means unavailable.",
        )
        self.assertIs(win._speed_table_note.get_next_sibling(), win._speed_help)
        self.assertIsInstance(win._speed_help, Gtk.MenuButton)
        self.assertEqual(win._speed_help.get_label(), "What the timings mean")
        paned = win._result_panes_by_mode["latency"]
        self.assertIs(win._speed_help.get_next_sibling(), paned)
        self.assertFalse(paned.results_scroll.get_overlay_scrolling())
        self.assertIs(paned.get_next_sibling(), win._speed_queue_separator)
        self.assertFalse(win._speed_queue_separator.get_visible())
        self.assertIs(win._results_content_stack.get_next_sibling(), win._context_separators["latency"])
        self.assertFalse(win._context_separators["latency"].get_visible())
        expander = win._speed_detail_expander
        self.assertIs(paned.get_end_child().get_first_child(), expander)
        self.assertEqual(expander.get_label(), "Model details")
        self.assertFalse(expander.get_expanded())
        self.assertFalse(expander.get_visible())
        detail_box = expander.get_child()
        self.assertIs(detail_box.get_first_child(), win._speed_finding_heading)
        self.assertIs(win._speed_finding_heading.get_next_sibling(), win._speed_interpretation)
        self.assertIs(win._speed_interpretation.get_next_sibling(), win._speed_reading_scroll)
        self.assertIs(reading.get_first_child(), win._speed_run_details)
        self.assertEqual(win._speed_run_details.get_label(), "All run times")
        self.assertIs(win._speed_run_details.get_child(), win._detail_label)
        self.assertFalse(win._speed_run_details.get_expanded())
        self.assertIs(win._speed_run_details.get_next_sibling(), win._speed_advanced)
        self.assertIs(win._speed_advanced.get_child(), win._speed_technical_label)
        self.assertIsNone(win._speed_advanced.get_next_sibling())
        self.assertEqual(win._speed_advanced.get_label(), "Advanced details")
        self.assertFalse(win._speed_advanced.get_expanded())
        self.assertFalse(win._detail_label.has_css_class("monospace"))
        self.assertTrue(win._speed_technical_label.has_css_class("monospace"))
        help_popover = win._speed_help.get_popover()
        self.assertIsInstance(help_popover, Gtk.Popover)
        help_label = help_popover.get_child()
        self.assertIsInstance(help_label, Gtk.Label)
        help_text = help_label.get_text()
        for bullet in (
            "• Starts answering: how long until the model begins its reply. Lower is faster.",
            "• Total time: how long until the reply finishes. Lower is faster.",
            "• Answer speed: how many pieces of text (called tokens by the service) arrived per second. "
            "Higher is faster; — means unavailable.",
            "• \"Typical\" means the middle result (median) of successful runs.",
            "• Measured on this computer; includes network delays. Speed does not measure answer quality.",
        ):
            self.assertIn(bullet, help_text)
        for label in (win._detail_label, win._speed_technical_label):
            self.assertTrue(label.get_wrap())
            self.assertEqual(label.get_wrap_mode(), Pango.WrapMode.WORD_CHAR)
            self.assertTrue(label.get_selectable())
        self.assertIsInstance(win._fp_technical.get_child(), Gtk.ScrolledWindow)
        detail_scroll = win._fp_technical.get_child()
        self.assertIs(detail_scroll, win._fp_detail_scroll)
        self.assertEqual(detail_scroll.get_policy(),
                         (Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC))
        self.assertTrue(detail_scroll.get_propagate_natural_height())
        self.assertEqual(detail_scroll.get_max_content_height(), 240)
        self.assertEqual(detail_scroll.get_min_content_height(), 0)
        self.assertFalse(detail_scroll.get_has_frame())
        self.assertFalse(detail_scroll.get_overlay_scrolling())
        self.assertFalse(detail_scroll.get_vexpand())
        self.assertIsInstance(self.scroll_child(detail_scroll), Gtk.TextView)
        self.assertEqual(
            self.scroll_child(detail_scroll).get_buffer(), win._fp_detail_buffer
        )


    def test_speed_lower_pane_minimum_keeps_detail_header_and_scroller_visible(self) -> None:
        win = self.ready_window(mode="latency")
        win._selected_models = ["model-a", "model-b"]
        win._speed_runs = 1
        win._records = [RunRecord(model, 1, stream_result()) for model in ("model-a", "model-b")]
        win._rebuild_results()
        pane = win._result_panes_by_mode["latency"]
        width = max(pane.get_width(),
                    *(widget.measure(Gtk.Orientation.HORIZONTAL, -1)[0]
                      for widget in (pane.header_widget, *tuple(win._result_rows.values())[:4])))
        collapsed_minimum = max(1, pane.get_end_child().measure(Gtk.Orientation.VERTICAL, width)[0])
        self.assertLess(collapsed_minimum, 64)
        minimum = pane.header_scroll.get_min_content_height() + pane.results_scroll.get_min_content_height()
        height = minimum + collapsed_minimum + 20
        with mock.patch.object(pane, "get_height", return_value=height):
            win._fit_result_panes("latency")
        self.assertLessEqual(pane.get_position(), height - collapsed_minimum)
        self.assertGreaterEqual(height - pane.get_position(), collapsed_minimum)
        self.assertGreaterEqual(pane.get_position(), minimum)

        win._speed_detail_expander.set_expanded(True)
        expanded_minimum = max(1, pane.get_end_child().measure(Gtk.Orientation.VERTICAL, width)[0])
        height = minimum + expanded_minimum + 20
        with mock.patch.object(pane, "get_height", return_value=height):
            win._fit_result_panes("latency")
        self.assertLessEqual(pane.get_position(), height - expanded_minimum)
        self.assertGreaterEqual(height - pane.get_position(), expanded_minimum)
        self.assertGreaterEqual(pane.get_position(), minimum)
        self.assertEqual(set(win._result_panes_by_mode), {"latency"})

    def test_expanded_speed_detail_shows_all_run_lines_at_default_size(self) -> None:
        win = self.ready_window(mode="latency")
        models = ["model-a", "model-b"]
        win._selected_models = models
        win._speed_runs = 5
        win._records = [
            RunRecord(model, run_index, stream_result())
            for model in models
            for run_index in range(1, 6)
        ]
        win._rebuild_results()
        win._stack.set_visible_child_name("results")
        win.set_default_size(1000, 760)
        win.present()
        pane = win._result_panes_by_mode["latency"]
        self.pump_until(
            lambda: pane.get_height() > 0 and pane.results_scroll.get_height() > 0,
            "result allocation",
        )
        win._fit_result_panes("latency")
        win._speed_detail_expander.set_expanded(True)
        win._speed_run_details.set_expanded(True)
        scroll = win._speed_reading_scroll
        self.pump_until(
            lambda: scroll.get_vadjustment().get_upper() > 0
            and scroll.get_height() >= scroll.get_vadjustment().get_upper(),
            "full expanded run reading",
        )
        self.assertIn("Run 5", win._detail_label.get_text())
        self.assertGreaterEqual(scroll.get_height(), scroll.get_vadjustment().get_upper())
        win.destroy()

    def test_expanded_technical_details_rebalance_and_clamp_result_panes(self) -> None:
        win = self.ready_window(mode="fingerprints")
        base = parsed()
        win._detection_results = [replace(base, model=f"model-{index}") for index in range(5)]
        win._rebuild_fingerprints()
        self.assertNotIn("fingerprints", win._result_panes_by_mode)
        page = win._fp_content_stack.get_child_by_name("content")
        self.assertIsInstance(page, Gtk.ScrolledWindow)
        self.assertIs(page, win._fp_page_scroll)
        self.assertEqual(page.get_policy(), (Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC))
        self.assertFalse(page.get_overlay_scrolling())
        self.assertFalse(page.get_has_frame())
        self.assertTrue(page.get_vexpand())
        self.assertTrue(page.get_hexpand())
        content = win._result_contents["fingerprints"]
        self.assertIs(self.scroll_child(page), content)
        self.assertIs(content.get_first_child(), win._fp_finding_box)
        table = win._fp_finding_box.get_next_sibling()
        self.assertIsNotNone(table)
        self.assertIs(table.get_first_child(), win._fp_header_scroll)
        self.assertIs(table.get_next_sibling(), win._fp_technical)
        self.assertIs(win._fp_technical.get_next_sibling(), win._provenance["fingerprints"][0])
        for label in (win._fp_found, win._fp_limits, win._fp_next):
            self.assertIn(label, self.descendants(win._fp_details_expander))
        self.assertEqual(
            win._fp_results_scroll.get_policy(),
            (Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.NEVER),
        )
        self.assertFalse(win._fp_results_scroll.get_vexpand())
        self.assertTrue(win._fp_results_scroll.get_propagate_natural_height())
        self.assertFalse(win._fp_results_scroll.get_overlay_scrolling())

        win._stack.set_visible_child_name("fingerprints")
        win.set_default_size(1000, 760)
        win.present()
        self.pump_until(lambda: win._fp_page_scroll.get_height() > 0, "page allocation")
        collapsed_natural = content.measure(Gtk.Orientation.VERTICAL, -1)[1]
        table_height = win._fp_results_scroll.get_height()
        win._fp_details_expander.set_expanded(True)
        self.pump_until(
            lambda: content.measure(Gtk.Orientation.VERTICAL, -1)[1] > collapsed_natural,
            "expanded details natural height",
        )
        self.assertEqual(win._fp_results_scroll.get_height(), table_height)
        expanded_natural = content.measure(Gtk.Orientation.VERTICAL, -1)[1]
        win._fp_technical.set_expanded(True)
        self.pump_until(
            lambda: content.measure(Gtk.Orientation.VERTICAL, -1)[1] > expanded_natural,
            "expanded technical natural height",
        )
        self.assertEqual(win._fp_results_scroll.get_height(), table_height)
        self.assertGreaterEqual(
            content.measure(Gtk.Orientation.VERTICAL, -1)[1], expanded_natural
        )
        win.destroy()


    def test_reduced_width_panes_share_horizontal_adjustment(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
            win.set_default_size(820, 600)
            self.assertEqual(win.get_default_size(), (820, 600))
            paned = win._results_list.get_ancestor(Gtk.Paned)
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
            self.assertFalse(list_scroll.get_overlay_scrolling())
            self.assertEqual(
                header_scroll.get_policy()[1], Gtk.PolicyType.NEVER
            )

            self.assertIsNone(win._fp_list.get_ancestor(Gtk.Paned))
            self.assertIs(
                win._fp_header_scroll.get_hadjustment(),
                win._fp_results_scroll.get_hadjustment(),
            )
            self.assertEqual(
                win._fp_header_scroll.get_policy(),
                (Gtk.PolicyType.EXTERNAL, Gtk.PolicyType.NEVER),
            )
            self.assertFalse(win._fp_header_scroll.get_has_frame())
            self.assertEqual(
                win._fp_results_scroll.get_policy(),
                (Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.NEVER),
            )
            self.assertFalse(win._fp_results_scroll.get_vexpand())
            self.assertTrue(win._fp_results_scroll.get_propagate_natural_height())
            self.assertFalse(win._fp_results_scroll.get_overlay_scrolling())
            self.assertEqual(
                win._fp_page_scroll.get_policy(),
                (Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC),
            )
            self.assertTrue(win.has_css_class(win._window_css_class))
            win.destroy()


    def test_accessible_labels_descriptions_and_focusability(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            with self.accessible_calls() as calls:
                _app, win = self.make_window()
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
                "Speed comparison advanced details",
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
                win._fp_found,
                win._fp_limits,
                win._fp_next,
                win._run_status,
                win._fp_status,
            ):
                self.assertTrue(widget.get_focusable())
            for widget in (win._fp_answer, win._fp_caveat, win._fp_probability_reason):
                self.assertTrue(widget.get_wrap())
                self.assertTrue(widget.get_selectable())
            self.assertTrue(win._fp_answer.get_wrap())
            self.assertEqual(win._fp_answer.get_wrap_mode(), Pango.WrapMode.WORD_CHAR)
            win.destroy()

    def test_native_labels_remain_associated_with_their_inputs(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
            speed_page = win._test_stack.get_child_by_name("latency")
            fingerprints_page = win._test_stack.get_child_by_name("fingerprints")
            associations = [
                ("Test type", win._test_type, win),
                ("Saved connection", win._profile_dropdown, win),
                ("Connection name", win._name_entry, win),
                ("API address", win._base_entry, win),
                ("API key", win._key_entry, win),
                ("Prompt", win._prompt_view, win),
                ("Runs per model", win._runs_spin, win),
                ("Max reply length (tokens)", win._max_tokens_spin, win),
                ("Stop if no data arrives (s)", win._stall_spin, speed_page),
                ("Maximum time per run (s)", win._duration_spin, win),
                ("Rounds", win._rounds_spin, fingerprints_page),
                ("Response wait limit (s)", win._detection_timeout_spin, fingerprints_page),
                ("Stop if no data arrives (s)", win._detection_stall_spin, fingerprints_page),
            ]
            for text, widget, root in associations:
                win._test_type.set_selected(0 if widget in (win._rounds_spin, win._detection_timeout_spin,
                                                            win._detection_stall_spin) else 1)
                win._connection_expander.set_expanded(True)
                win._advanced_connection.set_expanded(True)
                win._advanced.set_expanded(True)
                label = self.find_label(root, text)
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
            self.assertIn(win._rounds_spin, self.descendants(fingerprints_page))
            self.assertIn(win._detection_timeout_spin, self.descendants(fingerprints_page))
            self.assertIn(win._detection_stall_spin, self.descendants(fingerprints_page))
            self.assertEqual(
                win._detection_timeout_spin.get_tooltip_text(),
                "Time allowed for each reply to start; in streaming mode this waits for the first byte.",
            )
            self.assertEqual(
                win._detection_stall_spin.get_tooltip_text(),
                "Maximum time between response chunks before detection stops that reply.",
            )
            self.assertIn(
                "Each round sends three sequential number prompts. The response wait limit applies to each reply. "
                "Stop if no data arrives stops a reply when no new data arrives for that long. More rounds add "
                "another attempt at usable evidence; they do not confirm identity or combine into a stronger result.",
                [widget.get_text() for widget in self.descendants(fingerprints_page) if isinstance(widget, Gtk.Label)],
            )
            win.destroy()

    def test_essential_guidance_uses_normal_theme_contrast(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
            for widget in (
                win._start_hint,
                win._models_count,
                win._key_status,
                win._profile_caption,
                win._connection_status,
                win._models_status,
                win._run_status,
                win._fp_status,
                win._speed_interpretation,
                win._fp_answer,
                win._fp_caveat,
                win._fp_probability_reason,
                win._fp_found,
                win._fp_limits,
                win._fp_next,
                win._models_placeholder_label,
            ):
                self.assertFalse(widget.has_css_class("dim-label"))
            for widget in (
                win._mode_hint,
                win._base_url_hint,
                win._protocol_help,
                win._usage_caption,
                win._connection_summary,
                win._models_summary,
                win._start_step_summary,
            ):
                self.assertTrue(widget.has_css_class("dim-label"))
            win.destroy()

    def test_fingerprint_header_tooltips_and_long_value_tooltips(self) -> None:
        with self.accessible_calls() as calls:
            win = self.ready_window(mode="fingerprints")
        content = win._fp_content_stack.get_child_by_name("content")
        self.assertEqual(
            self.find_label(content, "Model").get_tooltip_text(),
            "Endpoint model being tested.",
        )
        self.assertEqual(
            self.find_label(content, "Rounds").get_tooltip_text(),
            "Rounds that produced a ranking / requested rounds. A ranking can be complete, partial, or uncalibrated.",
        )
        self.assertEqual(
            self.find_label(content, "Latest match").get_tooltip_text(),
            "First candidate in the latest ranked round. Each round is ranked separately; the table shows the latest round with a ranking, not a combined result.",
        )
        self.assertEqual(
            self.find_label(content, "Result").get_tooltip_text(),
            "Whether the latest ranked round is complete, partial, uncalibrated, or not usable.",
        )
        probability_header = self.find_label(content, "Match in library")
        self.assertIsNotNone(probability_header)
        self.assertEqual(
            probability_header.get_tooltip_text(),
            "Match probability within the installed fingerprint library; unavailable without three valid samples and a calibrated ranking. Calibration converts a candidate's score into a probability among the models in that library, not among all possible models.",
        )
        self.assertEqual(
            self.accessible_value(
                calls, probability_header, Gtk.AccessibleProperty.LABEL
            ),
            "Match in library",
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
                         ["Model", "Run results", "Starts answering", "Total time", "Answer speed"])
        for title, _width, tooltip in window.COLUMNS:
            label = self.find_label(content, title)
            self.assertIsNotNone(label)
            self.assertEqual(label.get_tooltip_text(), tooltip or None)
        win._selected_models = ["model-a"]
        win._speed_runs = 1
        win._records = [RunRecord("model-a", 1, replace(stream_result(), reasoning="Endpoint reasoning"))]
        win._rebuild_results()
        grid = win._results_list.get_row_at_index(0).get_child()
        self.assertIsNone(grid.get_child_at(5, 0))
        self.assertEqual(grid.get_child_at(1, 0).get_text(), "Worked")
        self.assertEqual(grid.get_child_at(1, 0).get_tooltip_text(), "The run worked.")
        self.assertEqual(grid.get_child_at(2, 0).get_text(), "0.10 s")
        self.assertTrue(grid.get_child_at(2, 0).has_css_class("heading"))
        self.assertEqual(
            grid.get_child_at(2, 0).get_tooltip_text(),
            "Fastest starter: lowest typical time to start answering among models with successful runs.",
        )
        self.assertEqual(grid.get_child_at(3, 0).get_text(), "0.5 s")
        self.assertEqual(grid.get_child_at(4, 0).get_text(), "about 6 pieces/s")
        self.assertEqual(
            grid.get_child_at(4, 0).get_tooltip_text(),
            "6.0 tokens/s — typical pieces of text counted by the service per second. Higher is faster.",
        )
        self.assertTrue(grid.get_child_at(3, 0).has_css_class("heading"))
        self.assertEqual(
            grid.get_child_at(3, 0).get_tooltip_text(),
            "Fastest finisher: lowest typical total time among models with successful runs.",
        )
        detail = win._detail_label.get_text()
        self.assertEqual(detail, "Run 1: worked — started answering after 0.10 s; finished in 0.5 s.")
        for text in ("response: Hello", "reasoning: Endpoint reasoning", "tokens/s", "decode tok/s", "First byte"):
            self.assertNotIn(text, detail)
        self.assertFalse(win._speed_advanced.get_expanded())
        technical = win._speed_technical_label.get_text()
        for value in ("First byte 80.0 ms", "Time to first text 100.0 ms", "Tokens 3",
                      "decode tok/s 6.0", "Stream-gaps p50 20.0 ms, p95 20.0 ms, max 20.0 ms",
                      "finish_reason=stop", "response: Hello", "reasoning: Endpoint reasoning",
                      "Run 1: Worked (HTTP 200)"):
            self.assertIn(value, technical)
        win._records = [RunRecord("model-a", 1, stream_result("error", ttft_ms=None))]
        win._rebuild_results()
        detail = win._detail_label.get_text()
        self.assertEqual(detail, "Run 1: failed — the request failed before a reply finished. Took 0.5 s.")
        self.assertNotIn("First text", detail)
        grid = win._results_list.get_row_at_index(0).get_child()
        for column in (2, 3, 4):
            self.assertEqual(grid.get_child_at(column, 0).get_text(), window.DASH)
            self.assertEqual(
                grid.get_child_at(column, 0).get_tooltip_text(),
                "Not available because no runs succeeded.",
            )
        win._records = [RunRecord("model-a", 1, replace(stream_result(), tokens=None, tps=None))]
        win._rebuild_results()
        grid = win._results_list.get_row_at_index(0).get_child()
        self.assertEqual(grid.get_child_at(4, 0).get_text(), window.DASH)
        self.assertEqual(
            grid.get_child_at(4, 0).get_tooltip_text(),
            "Not available because the service did not report how much text it counted.",
        )
        self.assertEqual(grid.get_child_at(2, 0).get_text(), "0.10 s")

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
        for text in (model, "Run results: Worked", "Starts answering: 0.10 s (lower is faster)",
                     "Total time: 0.5 s (lower is faster)",
                     "Answer speed: about 6 pieces/s (higher is faster)",
                     "Successful runs: 1 of 1 planned", "Attempted: 1", "Failed: 0",
                     "Stopped: 0", "Not run: 0", "; Fastest starter", "; Fastest finisher"):
            self.assertIn(text, speed)
        fingerprint = self.accessible_value(calls, win._fp_list.get_row_at_index(0), Gtk.AccessibleProperty.LABEL)
        for text in ("Model: selected-model", f"Latest match: {candidate}",
                     "Rounds: 1 of 2 produced a ranking", "Result: Complete",
                     "Match in library: 75%"):
            self.assertIn(text, fingerprint)

    def test_empty_state_buttons_are_centered_native_actions(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window()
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
            for mode, page_name in (("fingerprints", "fingerprints"), ("latency", "results")):
                with self.subTest(size=(width, height), mode=mode):
                    win = self.ready_window(mode=mode)
                    models = ["long-model-" + "x" * 100 + str(index) for index in range(3)]
                    if mode == "fingerprints":
                        win._detection_results = [replace(parsed(), model=model) for model in models]
                        win._rebuild_fingerprints()
                        win._fp_technical.set_expanded(True)
                        rows = win._detection_rows
                    else:
                        win._selected_models = models
                        win._records = [RunRecord(model, 1, replace(stream_result(), content="long answer\n" * 100)) for model in models]
                        win._rebuild_results()
                        win._speed_detail_expander.set_expanded(True)
                        win._speed_advanced.set_expanded(True)
                        rows = win._result_rows
                    win._stack.set_visible_child_name(page_name)
                    win.set_default_size(width, height)
                    win.present()
                    if mode == "fingerprints":
                        self.pump_until(
                            lambda: win._fp_page_scroll.get_height() > 0
                            and win._fp_results_scroll.get_height() > 0,
                            "fingerprint page allocation",
                        )
                        self.assertEqual((win.get_width(), win.get_height()), (width, height))
                        self.assertTrue(win._fp_header_scroll.get_mapped())
                        list_height = win._fp_list.measure(Gtk.Orientation.VERTICAL, -1)[1]
                        self.assertGreaterEqual(win._fp_results_scroll.get_height(), list_height)
                        self.assertGreaterEqual(
                            win._fp_page_scroll.get_vadjustment().get_upper(),
                            win._fp_page_scroll.get_height(),
                        )
                        for row in list(rows.values())[:2]:
                            valid, bounds = row.compute_bounds(win._fp_list)
                            self.assertTrue(valid)
                            self.assertGreater(bounds.get_height(), 0)
                            self.assertLessEqual(
                                bounds.get_y() + bounds.get_height(), list_height
                            )
                    else:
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
            ("Prompt", config.prompt), ("Runs per model", config.runs), ("Max reply length (tokens)", config.max_tokens),
            ("Stop if no data arrives (s)", config.stall_timeout_s), ("Maximum time per run (s)", config.max_duration_s),
            ("Ask for reported token counts", config.request_usage),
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
        self.assertEqual(summary.get_text(), "Original test: First")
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
        win._detection_stall_spin.set_value(75)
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
        self.assertEqual((config.rounds, config.timeout_s, config.stall_timeout_s), (2, 45, 75))
        self.assertEqual(config.protocol, "chat-completions")
        self.assertEqual(snapshot.settings, (
            ("Protocol", "Chat Completions"),
            ("Rounds", 2), ("Response wait limit (s)", 45),
            ("Stop if no data arrives (s)", 75), ("Samples per round", 3),
            ("Parallel responses", 1), ("Update check", False),
        ))
        self.assertNotIn(key, repr(snapshot) + win._provenance["fingerprints"][2].get_text())
        self.assertIn(
            "Rounds: 2", win._provenance["fingerprints"][2].get_text()
        )
        self.assertEqual(win._provenance["fingerprints"][0].get_text(), "Original test: First")
        win._capture_snapshot(
            "fingerprints", "https://first.test/v1", ["model-a"], (("Protocol", "Responses"),)
        )
        self.assertEqual(
            win._provenance["fingerprints"][0].get_text(),
            "Original test: First · Responses",
        )
        self.assertIn("Endpoint: https://first.test/v1", win._provenance["fingerprints"][2].get_text())
        win._queue_active = False
        win._rounds_spin.set_value(7)
        win._selected_models.append("later-model")
        self.assertEqual(dict(snapshot.settings)["Rounds"], 2)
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
                    dict(win._snapshots["latency"].settings)["Ask for reported token counts"],
                    expected,
                )
                win._queue_active = False

    def test_result_reports_freeze_settings_redact_keys_and_exclude_private_text(self) -> None:
        key = "original-private-key"
        win = self.ready_window(key=key, prompt="private full prompt")
        win._capture_snapshot("latency", "https://user:password@first.test/v1?token=private#secret",
                              ["model-a", "model-b", "not-run"], win._current_test_settings("latency"))
        win._snapshots["latency"] = replace(win._snapshots["latency"], profile_name=f"Profile {key}")
        win._records = [RunRecord("model-a", 1, replace(stream_result(), content="private generated answer",
                                                    reasoning="private reported reasoning")),
                        RunRecord("model-b", 1, stream_result("error", error="private error", http_status=500, ttft_ms=None))]
        win._waiting_states["latency"] = {"not-run": "Not run"}
        original = win._result_report("latency")
        win._keys.clear()
        win._key_entry.set_text("new-key")
        win._prompt_view.get_buffer().set_text("edited setup prompt")
        win._base_entry.set_text("https://edited.test/v3")
        self.assertEqual(win._result_report("latency"), original)
        for secret in (key, "user:password", "token=private", "#secret", "private full prompt",
                       "private generated answer", "private reported reasoning", "private error", "edited setup prompt", "edited.test"):
            self.assertNotIn(secret, original)
        self.assertIn("[redacted]", original)
        self.assertIn("model-b", original)
        self.assertIn("not-run", original)
        self.assertIn("First text: — ms", original)
        self.assertIn("not answer quality", original)

    def test_fingerprint_report_keeps_unknown_evidence_and_all_models(self) -> None:
        win = self.ready_window(mode="fingerprints")
        win._capture_snapshot("fingerprints", "https://first.test/v1", ["model-a", "not-run"],
                              win._current_test_settings("fingerprints"))
        win._detection_results = [replace(parsed(), model="model-a")]
        report = win._result_report("fingerprints")
        self.assertIn("Probability within library", report)
        self.assertIn("not verified upstream identity", report)
        self.assertIn(
            "Cross-round consistency: unavailable — needs at least two ranked rounds with an identified "
            "candidate (1 available).",
            report,
        )
        self.assertEqual(report.count("Cross-round consistency:"), 1)
        self.assertIn(
            "Cross-round consistency reports top-candidate agreement across ranked rounds with an identified "
            "candidate; it does not combine probabilities or strengthen identity evidence.",
            report,
        )
        not_run = report.split("not-run\n", 1)[1].split("\n\n", 1)[0]
        self.assertNotIn("Cross-round consistency:", not_run)
        self.assertIn("Stop if no data arrives (s): 60", report)
        self.assertIn("not-run\nEvidence: no result returned", report)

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
            _app, win = self.make_window()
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
        placeholder = (
            f".{win._window_css_class} entry > text > placeholder "
            "{ opacity: 0.55; font-style: italic; }"
        )
        progress = (
            f".{win._window_css_class} progressbar.fingerprint-progress > trough "
            "{ min-height: 10px; }"
        )
        with mock.patch.object(win, "_theme_color", side_effect=colors.get), \
                mock.patch.object(win, "_active_theme_name", return_value="Adwaita"), \
                mock.patch.object(win._selection_provider, "load_from_string") as load:
            win._refresh_selection_contrast()
            css = load.call_args.args[0]
            self.assertEqual(
                css,
                f"{window.COMPACT_TABS_CSS}\n{placeholder}\n{progress}\n"
                f".{win._selection_class} row:selected label {{ color: rgb(0, 0, 0); }}",
            )
            for listbox in (win._results_list, win._fp_list):
                self.assertTrue(listbox.has_css_class(win._selection_class))
            colors["theme_selected_bg_color"] = tuple(value / 255 for value in (21, 83, 158))
            win._refresh_selection_contrast()
            load.assert_called_with(f"{window.COMPACT_TABS_CSS}\n{placeholder}\n{progress}")
            colors["theme_selected_bg_color"] = None
            win._refresh_selection_contrast()
            load.assert_called_with(f"{window.COMPACT_TABS_CSS}\n{placeholder}\n{progress}")
            colors["theme_selected_bg_color"] = (0.0, 0.0, 0.0)
            colors["theme_selected_fg_color"] = None
            win._refresh_selection_contrast()
            load.assert_called_with(f"{window.COMPACT_TABS_CSS}\n{placeholder}\n{progress}")



    def test_breeze_scrollbar_minimums_are_scoped_to_the_window(self) -> None:
        win = self.ready_window()
        self.assertTrue(win.has_css_class(win._window_css_class))
        expected = (
            f"{window.COMPACT_TABS_CSS}\n"
            f".{win._window_css_class} entry > text > placeholder {{ opacity: 0.55; font-style: italic; }}\n"
            f".{win._window_css_class} progressbar.fingerprint-progress > trough {{ min-height: 10px; }}\n"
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
            "Finished: 2 of 2 runs worked. Select a model to review its results.",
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
            self.assertIn(row.model_name, win._speed_finding_heading.get_text())
            self.assertIn("worked — started answering", win._detail_label.get_text())
        self.assertIn("Speed does not measure answer quality", win._speed_interpretation.get_text())

    def test_speed_loopback_auth_errors_complete_queue(self) -> None:
        win = self.start_loopback_window("wrong-key")
        win._start_button.emit("clicked")
        self.pump_until(
            lambda: not win._queue_active and win._run_status.get_text().startswith("Finished:"),
            f"auth completion ({win._run_status.get_text()})",
        )
        self.assertEqual(
            win._run_status.get_text(),
            "Finished: 0 of 2 runs worked. Select a model to review its results.",
        )
        self.assertTrue(win._run_status.get_visible())
        self.assertEqual([record.model for record in win._records], ["mock-fast", "mock-slow"])
        self.assertEqual([record.result.status for record in win._records], ["error", "error"])
        self.assertEqual(win._results_list.get_row_at_index(0).model_name, "mock-fast")
        self.assertEqual(win._results_list.get_row_at_index(1).model_name, "mock-slow")
        self.assertFalse(win._progress.get_visible())
        self.assertEqual(win._progress.get_fraction(), 1.0)
        self.assertEqual(
            win._queue_disclosures["latency"].get_label_widget().get_text(),
            "Queue history — 2 failed",
        )

        first_row = win._results_list.get_row_at_index(0)
        win._results_list.select_row(first_row)
        win._on_result_selected(win._results_list, first_row)
        self.assertIn("the service rejected the API key or its permissions",
                      win._detail_label.get_text())
        self.assertNotIn("HTTP 401", win._detail_label.get_text())
        self.assertIn("HTTP 401", win._speed_technical_label.get_text())
        second_row = win._results_list.get_row_at_index(1)
        win._results_list.select_row(second_row)
        win._on_result_selected(win._results_list, second_row)
        self.assertIn("the service rejected the API key or its permissions",
                      win._detail_label.get_text())
        self.assertIn("HTTP 401", win._speed_technical_label.get_text())
        self.assertNotIn("No runs have finished yet.", win._speed_interpretation.get_text())



@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class ConnectionRefinementTests(UITestCase):
    def test_models_error_stays_in_models_and_shows_plain_error_with_details(self):
        win = self.ready_window()
        win._show_setup_step("models")
        win._fetch_focus_hint = True
        win._watch_models_adjustment()
        with mock.patch.object(win, "_announce_status") as announce, \
                mock.patch.object(win._fetch_button, "grab_focus") as focus:
            win._handle_models_error("HTTP 401: bad key", win._discovery_scope())
        self.assertTrue(win._models_expander.get_expanded())
        self.assertFalse(win._connection_expander.get_expanded())
        self.assertEqual(win._models_status.get_text(), FETCH_ERROR)
        self.assertTrue(win._models_error_details.get_visible())
        self.assertFalse(win._models_error_details.get_expanded())
        self.assertEqual(win._models_error_detail_label.get_text(), "HTTP 401: bad key")
        announce.assert_called_once_with(FETCH_ERROR)
        focus.assert_called_once()
        self.assertFalse(win._fetch_focus_hint)
        self.assertEqual(win._models_adjust_handler, 0)

        with mock.patch.object(window.threading, "Thread"):
            win._on_fetch(win._fetch_button)
        self.assertFalse(win._models_error_details.get_visible())
        self.assertFalse(win._models_error_details.get_expanded())
        self.assertEqual(win._models_error_detail_label.get_text(), "")
        win._handle_models_ok([DiscoveredModel("model-a")], win._discovery_scope())
        self.assertFalse(win._models_error_details.get_visible())

        win._handle_models_error("Second failure", win._discovery_scope())
        self.assertTrue(win._models_error_details.get_visible())
        win._handle_models_ok([DiscoveredModel("model-b")], win._discovery_scope())
        self.assertFalse(win._models_error_details.get_visible())
        self.assertEqual(win._models_error_detail_label.get_text(), "")
        win.destroy()

    def test_blank_profile_auto_names_and_hides_initial_delete(self):
        profile = new_profile()
        state = FakeState([profile])
        with self.patches(state):
            _app, win = self.make_window()
            win._handle_keys_loaded(({}, None))
            self.assertEqual(win._profile_dropdown.get_model().get_string(0), "Unnamed connection")
            self.assertEqual(win._profile_dropdown.get_tooltip_text(), "Unnamed connection")
            self.assertFalse(win._delete_button.get_visible())
            win._base_entry.set_text("https://api.example.com/v1")
            self.assertTrue(win._commit_current_profile())
            self.assertEqual(win._current_profile.name, "api.example.com")
            self.assertEqual(win._name_entry.get_text(), "api.example.com")
            self.assertEqual(win._profile_dropdown.get_model().get_string(0), "api.example.com")
            self.assertEqual(state.profiles[0].name, "api.example.com")
            self.assertTrue(win._delete_button.get_visible())
            win.destroy()

        for address in ("", "not a url", "https://"):
            with self.subTest(address=address):
                blank_state = FakeState([new_profile()])
                with self.patches(blank_state):
                    _app, other = self.make_window()
                    other._handle_keys_loaded(({}, None))
                    other._base_entry.set_text(address)
                    self.assertTrue(other._commit_current_profile())
                    self.assertEqual(other._current_profile.name, "")
                    self.assertEqual(other._name_entry.get_text(), "")
                    saved_names = [item.name for item in blank_state.profiles]
                    self.assertNotIn("New connection", saved_names)
                    self.assertNotIn("Untitled connection", saved_names)
                    other.destroy()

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
        models = [row.model_name for row in win._model_rows]
        selected = win._checked_models()
        with mock.patch.object(window.threading, "Thread"):
            win._on_fetch(win._fetch_button)
        generation = win._fetch_generation
        self.assertTrue(win._cancel_fetch_button.get_visible())
        self.assertTrue(win._cancel_fetch_button.get_sensitive())
        self.assertFalse(win._stop_button.get_sensitive())
        win._fetch_focus_hint = True
        win._watch_models_adjustment()
        win._models_error_detail_label.set_text("Stale details")
        win._models_error_details.set_visible(True)
        win._models_error_details.set_expanded(True)
        with mock.patch.object(win._fetch_button, "grab_focus") as focus, \
                mock.patch.object(win, "_announce_status") as announce:
            win._cancel_fetch_button.emit("clicked")
        message = "Model fetch cancelled. Existing models are unchanged."
        announce.assert_called_once_with(message)
        focus.assert_called_once()
        self.assertEqual(win._models_status.get_text(), message)
        self.assertFalse(win._models_error_details.get_visible())
        self.assertFalse(win._models_error_details.get_expanded())
        self.assertEqual(win._models_error_detail_label.get_text(), "")
        self.assertEqual(win._fetch_generation, generation + 1)
        self.assertFalse(win._fetching)
        self.assertFalse(win._fetch_focus_hint)
        self.assertEqual(win._models_adjust_handler, 0)
        self.assertFalse(win._cancel_fetch_button.get_visible())
        self.assertTrue(win._fetch_button.get_sensitive())
        self.assertEqual(win._fetch_button.get_label(), "_Fetch models")
        self.assertEqual([row.model_name for row in win._model_rows], models)
        self.assertEqual(win._checked_models(), selected)
        self.assertFalse(win._stop_event.is_set())
        for kind, value in (("models_ok", [DiscoveredModel("obsolete")]), ("models_error", "Obsolete failure")):
            win._events.put((kind, (generation, scope, value)))
        win._drain_events()
        self.assertEqual(win._models_status.get_text(), message)
        self.assertEqual(win._checked_models(), selected)
        self.assertEqual([row.model_name for row in win._model_rows], models)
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
                self.assertNotIn("obsolete", [row.model_name for row in win._model_rows])
                win._events.put((outcome, (current_generation, scope, current_value)))
                win._drain_events()
                self.assertFalse(win._fetching)
                self.assertFalse(win._cancel_fetch_button.get_visible())
                if outcome == "models_ok":
                    self.assertEqual(win._checked_models(), ["current"])
                else:
                    self.assertEqual(win._models_status.get_text(), FETCH_ERROR)
                    self.assertTrue(win._models_error_details.get_visible())
                    self.assertFalse(win._models_error_details.get_expanded())
                    self.assertEqual(win._models_error_detail_label.get_text(), "Current failure")
                    self.assertEqual(win._checked_models(), selected)
                win.destroy()

    def test_changed_scope_discovery_events_do_not_replace_available_models(self):
        for kind, value in (("models_ok", [DiscoveredModel("obsolete")]),
                            ("models_error", "Old endpoint rejected the key")):
            with self.subTest(kind=kind):
                win = self.ready_window()
                selected = win._checked_models()
                models = [row.model_name for row in win._model_rows]
                with mock.patch.object(window.threading, "Thread"):
                    win._on_fetch(win._fetch_button)
                scope = win._discovery_scope()
                win._base_entry.set_text(" https://first.test/v1/ ")
                self.assertEqual(win._discovery_scope(), scope)
                win._base_entry.set_text("https://changed.test/v1")
                win._events.put((kind, (win._fetch_generation, scope, value)))
                win._drain_events()
                self.assertEqual(win._models_status.get_text(), "The connection changed. Fetch models again.")
                self.assertEqual(win._connection_status.get_text(), "")
                self.assertTrue(win._connection_expander.get_expanded())
                self.assertFalse(win._fetching)
                self.assertTrue(win._fetch_button.get_sensitive())
                self.assertEqual(win._checked_models(), selected)
                self.assertEqual([row.model_name for row in win._model_rows], models)
                win.destroy()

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
        win._records = [RunRecord("model-a", 1, stream_result())]
        for failure in ("_commit_current_profile", "_save_config"):
            with self.subTest(failure=failure), mock.patch.object(win, "_commit_current_profile", return_value=failure != "_commit_current_profile"), \
                    mock.patch.object(win, "_save_config", return_value=failure != "_save_config"):
                self.assertTrue(win._on_close_request(win))
                dialog = win._close_review_dialog
                close_results = []
                with mock.patch.object(win, "close", side_effect=lambda: close_results.append(win._on_close_request(win))):
                    dialog.discard_button.emit("clicked")
                self.assertEqual(close_results, [True])
                self.assertFalse(win._close_accepted)
                self.assertEqual(len(win._records), 1)
                self.assertEqual(win._fetch_generation, generation)
                self.assertTrue(win._fetching)
                self.assertFalse(win._stop_event.is_set())
        with mock.patch.object(win, "_commit_current_profile", return_value=True), \
                mock.patch.object(win, "_save_config", return_value=True):
            self.assertTrue(win._on_close_request(win))
            close_results = []
            with mock.patch.object(win, "close", side_effect=lambda: close_results.append(win._on_close_request(win))):
                win._close_review_dialog.discard_button.emit("clicked")
            self.assertEqual(close_results, [False])
        self.assertEqual(win._fetch_generation, generation + 1)
        self.assertFalse(win._fetching)
        self.assertTrue(win._stop_event.is_set())
        status = win._models_status.get_text()
        for kind, value in (("models_ok", [DiscoveredModel("after-close")]), ("models_error", "Late close failure")):
            win._events.put((kind, (generation, scope, value)))
        win._drain_events()
        self.assertEqual(win._models_status.get_text(), status)
        self.assertEqual(win._checked_models(), selected)
        self.assertNotIn("after-close", [row.model_name for row in win._model_rows])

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
        self.assertTrue(win._models_expander.get_expanded())
        self.assertFalse(win._connection_expander.get_expanded())
        self.assertEqual(
            win._models_status.get_text(),
            "No models returned. Check the API address and API key, then try Fetch models again.",
        )
        win._connection_expander.set_expanded(False)
        win._handle_models_ok([DiscoveredModel("foreign")], (scope[0], "https://other.test/v1", scope[2]))
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertNotIn("foreign", [row.model_name for row in win._model_rows])

    def test_connection_summary_is_current_safe_and_manual_collapse_does_not_commit(self):
        win = self.ready_window(key="private-key")
        profile = win._current_profile
        win._name_entry.set_text("Edited private-key")
        win._base_entry.set_text("https://user:pass@edited.test/v2?token=secret#fragment")
        with mock.patch.object(win, "_commit_current_profile") as commit:
            win._connection_expander.set_expanded(False)
            self.assertFalse(win._connection_expander.get_expanded())
            win._show_setup_step("models")
        commit.assert_not_called()
        self.assertIs(win._current_profile, profile)
        self.assertFalse(win._connection_expander.get_expanded())
        self.assertTrue(win._models_expander.get_expanded())
        text = win._connection_summary.get_text()
        for value in ("https://edited.test/v2", win._key_status.get_text()):
            self.assertIn(value, text)
        self.assertNotIn("Chat Completions", text)
        for value in ("private-key", "user:pass", "token:secret", "token=secret", "#fragment"):
            self.assertNotIn(value, text)
        self.assertNotIn("Edited", text)
        self.assertEqual(win._connection_summary.get_tooltip_text(), text)
        self.assertTrue(win._connection_summary.get_visible())
        self.assertFalse(win._models_summary.get_visible())
        win._protocol_dropdown.set_selected(1)
        win._refresh_connection_summary()
        self.assertIn("Responses", win._connection_summary.get_text())
        win._protocol_dropdown.set_selected(0)
        win._refresh_connection_summary()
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
            lambda: win._handle_key_error("Key store unavailable"),
            lambda: win._base_entry.set_text("https://changed.test/v1"),
            lambda: win._protocol_dropdown.set_selected(1),
        ):
            with self.subTest(recover=recover):
                win._show_setup_step("models")
                self.assertFalse(win._connection_expander.get_expanded())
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
        win._show_setup_step("models")
        self.assertFalse(win._connection_expander.get_expanded())
        expanded = []
        with mock.patch.object(win._key_entry, "grab_focus", side_effect=lambda: expanded.append(win._connection_expander.get_expanded())):
            win._focus_requirement()
        self.assertEqual(expanded, [True])

    def test_compact_scroll_preserves_fitting_first_row_but_aligns_clipped_rows(self):
        win = self.ready_window()
        win._show_setup_step("models")
        self.assertFalse(win._connection_expander.get_expanded())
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
class CloseReviewTests(UITestCase):
    def evidence_window(self):
        win = self.ready_window()
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._detection_results = [parsed()]
        for mode in ("latency", "fingerprints"):
            win._capture_snapshot(mode, "https://first.test/v1", ["model-a"], win._current_test_settings(mode))
        win._rebuild_results()
        win._rebuild_fingerprints()
        return win

    def test_idle_empty_close_saves_without_review(self):
        win = self.ready_window()
        self.assertFalse(win._on_close_request(win))
        self.assertIsNone(win._close_review_dialog)
        self.assertTrue(win._stop_event.is_set())

    def test_results_close_review_and_keep_open_preserve_both_modes(self):
        win = self.evidence_window()
        records, detections = list(win._records), list(win._detection_results)
        self.assertTrue(win._on_close_request(win))
        dialog = win._close_review_dialog
        self.assertIsNotNone(dialog)
        self.assertEqual(dialog.heading.get_text(), "Close and discard these results?")
        self.assertEqual(dialog.get_title(), "Close LLM Model Tester?")
        self.assertTrue(dialog.get_modal())
        self.assertIs(dialog.get_transient_for(), win)
        self.assertIs(dialog.get_default_widget(), dialog.keep_button)
        self.assertEqual(dialog.keep_button.get_label(), "Keep open")
        self.assertEqual(dialog.discard_button.get_label(), "Close and discard")
        self.assertTrue(dialog.discard_button.has_css_class("destructive-action"))
        error_color = win._theme_color("error_color")
        if error_color is not None:
            self.assertIn("button.destructive-action", win._selection_provider.to_string())
        self.assertEqual(set(dialog.copy_buttons), {"latency", "fingerprints"})
        self.assertEqual(dialog.copy_buttons["latency"].get_label(), "Copy speed report")
        self.assertEqual(dialog.copy_buttons["fingerprints"].get_label(), "Copy fingerprint report")
        self.assertTrue(all(button.get_sensitive() for button in dialog.copy_buttons.values()))
        copy_row = dialog.copy_buttons["latency"].get_parent()
        self.assertIs(copy_row, dialog.copy_buttons["fingerprints"].get_parent())
        self.assertEqual(copy_row.get_orientation(), Gtk.Orientation.HORIZONTAL)
        self.assertEqual(copy_row.get_halign(), Gtk.Align.START)
        self.assertEqual(copy_row.get_spacing(), 8)
        for button in dialog.copy_buttons.values():
            self.assertFalse(button.get_hexpand())
            self.assertEqual(button.get_halign(), Gtk.Align.FILL)
        for text in ("Your connections and settings are saved.", "cannot be recovered after closing.",
                     "Copy a report first", "prompts, generated text, extra service details, and keys."):
            self.assertIn(text, dialog.warning.get_text())
        self.assertFalse(win._base_entry.get_sensitive())
        self.assertFalse(win._start_button.get_sensitive())
        for mode in ("latency", "fingerprints"):
            for action in ("run", "models", "setup"):
                with self.subTest(mode=mode, action=action), \
                        mock.patch.object(win, "_setup_workflow") as setup:
                    win._result_action(mode, action)
                    setup.assert_not_called()
        with mock.patch.object(dialog, "present") as present:
            self.assertTrue(win._on_close_request(win))
        present.assert_called_once()
        self.assertIs(win._close_review_dialog, dialog)
        self.assertEqual(win._records, records)
        self.assertEqual(win._detection_results, detections)
        self.assertFalse(win._stop_event.is_set())
        dialog.keep_button.emit("clicked")
        self.assertIsNone(win._close_review_dialog)
        self.assertEqual(win._records, records)
        self.assertEqual(win._detection_results, detections)
        self.assertFalse(win._stop_event.is_set())
        self.assertTrue(win._base_entry.get_sensitive())
        with mock.patch.object(win, "close") as close:
            win._finish_close_review(dialog, True)
        close.assert_not_called()

    def test_close_and_discard_uses_real_close_callback(self):
        win = self.evidence_window()
        win.present()
        self.pump_until(lambda: win.get_width() > 0, "window before close acceptance")
        self.assertTrue(win._on_close_request(win))
        dialog = win._close_review_dialog
        with mock.patch.object(win, "_finish_close", wraps=win._finish_close) as finish:
            dialog.discard_button.emit("clicked")
        finish.assert_called_once()
        self.assertIsNone(win._close_review_dialog)
        self.assertFalse(win._close_accepted)
        self.assertTrue(win._stop_event.is_set())

    def test_accepted_close_returns_false_without_reopening_review(self):
        win = self.evidence_window()
        win._close_accepted = True
        self.assertFalse(win._on_close_request(win))
        self.assertIsNone(win._close_review_dialog)
        self.assertTrue(win._stop_event.is_set())
        win._close_accepted = False

    def test_active_close_review_explains_stop_and_disables_copy(self):
        for has_results in (False, True):
            with self.subTest(has_results=has_results):
                win = self.evidence_window() if has_results else self.ready_window()
                session = FakeFingerprintSession()
                win._fingerprint_session = session
                win._queue_active = True
                self.assertTrue(win._on_close_request(win))
                dialog = win._close_review_dialog
                self.assertEqual(dialog.heading.get_text(), "Stop the running test and discard these results?" if has_results else "Stop the running test and close?")
                self.assertIn("A test is still running; closing stops it.", dialog.warning.get_text())
                self.assertIn("Copying is unavailable while a test runs.", dialog.warning.get_text())
                self.assertIn("Choose Keep open, stop the test, then copy the report.", dialog.warning.get_text())
                self.assertTrue(all(not button.get_sensitive() for button in dialog.copy_buttons.values()))
                if not has_results:
                    self.assertEqual(dialog.copy_buttons, {})
                self.assertFalse(win._stop_event.is_set())
                self.assertFalse(session.stopping)
                dialog.keep_button.emit("clicked")
                self.assertTrue(win._queue_active)
                self.assertFalse(session.stopping)
                win._queue_active = False

    def test_save_failure_vetoes_real_close_and_preserves_evidence_and_fetch(self):
        win = self.evidence_window()
        records, detections = list(win._records), list(win._detection_results)
        with mock.patch.object(window.threading, "Thread"):
            win._on_fetch(win._fetch_button)
        generation = win._fetch_generation
        win.present()
        self.pump_until(lambda: win.get_width() > 0, "window before close veto")
        self.assertTrue(win._on_close_request(win))
        dialog = win._close_review_dialog
        with mock.patch.object(window, "save_config", side_effect=OSError("disk full")), \
                mock.patch.object(win, "_finish_close", wraps=win._finish_close) as finish:
            dialog.discard_button.emit("clicked")
        finish.assert_called_once()
        self.assertIsNone(win._close_review_dialog)
        self.assertFalse(win._close_accepted)
        self.assertTrue(win.get_visible())
        self.assertFalse(win._stop_event.is_set())
        self.assertEqual(win._fetch_generation, generation)
        self.assertTrue(win._fetching)
        self.assertEqual(win._records, records)
        self.assertEqual(win._detection_results, detections)
        self.assertIn("Could not save settings: disk full", win._connection_status.get_text())
        self.assertTrue(win._on_close_request(win))
        self.assertIsNotNone(win._close_review_dialog)
        win._close_review_dialog.keep_button.emit("clicked")

    def test_dialog_copy_reports_feedback_and_preserves_both_modes(self):
        win = self.evidence_window()
        records, detections = list(win._records), list(win._detection_results)
        self.assertTrue(win._on_close_request(win))
        dialog = win._close_review_dialog
        clipboard = mock.Mock()
        with mock.patch.object(win, "get_clipboard", return_value=clipboard), \
                mock.patch.object(window.GLib, "timeout_add", return_value=0):
            for mode, button in dialog.copy_buttons.items():
                button.emit("clicked")
                self.assertEqual(dialog.feedback.get_text(), "Copied report to clipboard.")
                self.assertEqual(clipboard.set.call_args.args, (win._result_report(mode),))
            clipboard.set.side_effect = RuntimeError("clipboard unavailable")
            dialog.copy_buttons["latency"].emit("clicked")
        self.assertEqual(dialog.feedback.get_text(), "Failed to copy result report.")
        self.assertIs(win._close_review_dialog, dialog)
        self.assertEqual(win._records, records)
        self.assertEqual(win._detection_results, detections)
        self.assertFalse(win._stop_event.is_set())
        dialog.keep_button.emit("clicked")

    def test_escape_and_window_manager_reject_without_closing_parent(self):
        win = self.evidence_window()
        for action in ("escape", "window-manager"):
            with self.subTest(action=action):
                self.assertTrue(win._on_close_request(win))
                dialog = win._close_review_dialog
                if action == "escape":
                    controllers = dialog.observe_controllers()
                    controller = next(controllers.get_item(index) for index in range(controllers.get_n_items())
                                      if isinstance(controllers.get_item(index), Gtk.ShortcutController))
                    shortcut = controller.get_item(0)
                    self.assertEqual(shortcut.get_trigger().to_string(), "Escape")
                    self.assertTrue(shortcut.get_action().activate(Gtk.ShortcutActionFlags.EXCLUSIVE, dialog, None))
                else:
                    dialog.close()
                self.assertIsNone(win._close_review_dialog)
                self.assertEqual(len(win._records), 1)
                self.assertEqual(len(win._detection_results), 1)
                self.assertFalse(win._stop_event.is_set())


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class FingerprintFindingTests(UITestCase):
    def test_selected_finding_names_candidate_and_explains_library_limits(self):
        win = self.ready_window(mode="fingerprints")
        self.assertFalse(win._fp_finding_box.get_visible())
        self.render_detection(win, parsed())
        self.assertEqual(
            win._fp_answer.get_text(),
            "Likely Bank-First — 75% within the installed library",
        )
        self.assertEqual(
            win._fp_caveat.get_text(),
            "Within the installed library only; this does not verify the endpoint's identity.",
        )
        self.assertTrue(win._fp_finding_box.get_visible())
        self.assertTrue(win._fp_answer.get_visible())
        self.assertTrue(win._fp_answer.get_wrap())
        self.assertEqual(win._fp_answer.get_wrap_mode(), Pango.WrapMode.WORD_CHAR)
        self.assertTrue(win._fp_answer.get_selectable())
        self.assertTrue(win._fp_caveat.get_visible())
        self.assertTrue(win._fp_caveat.get_selectable())
        self.assertFalse(win._fp_details_expander.get_expanded())
        self.assertEqual(win._fp_details_expander.get_label(), "How this result is calculated")
        self.assertEqual(
            win._fp_model.get_text(),
            "Model: selected-model",
        )
        self.assertTrue(win._fp_model.get_selectable())
        self.assertEqual(win._fp_model.get_wrap_mode(), Pango.WrapMode.WORD_CHAR)
        self.assertEqual(
            win._fp_help_label.get_text(),
            "• Compares replies from one round with the models in the installed fingerprint library.\n"
            "• A percentage is the library's estimate for the top match among its models, not general accuracy.\n"
            "• A percentage appears only when all three replies in a round were usable and the library can calibrate that round. Partial means some replies were unusable; Uncalibrated means the round could not be calibrated.",
        )
        self.assertNotIn("75%", win._fp_help_label.get_text())
        self.assertEqual(win._fp_probability_reason.get_text(), "")
        self.assertFalse(win._fp_probability_reason.get_visible())
        self.assertFalse(win._fp_problem_box.get_visible())
        self.assertFalse(win._fp_failures.get_visible())
        self.assertFalse(hasattr(win, "_fp_calibration_expander"))
        details = win._fp_details_expander.get_child()
        for label in (win._fp_found, win._fp_consistency, win._fp_limits, win._fp_next):
            self.assertTrue(label.get_focusable())
            self.assertTrue(label.get_visible())
            self.assertTrue(label.get_wrap())
            self.assertTrue(label.get_selectable())
            self.assertIn(label, self.descendants(details))
            self.assertNotIn(win._fp_technical, self.ancestors(label))
        self.assertEqual(win._fp_found.get_text(), "Found: round 1 produced a complete ranking.")
        self.assertEqual(
            win._fp_consistency.get_text(),
            "Cross-round consistency: unavailable — needs at least two ranked rounds with an identified candidate (1 available).",
        )
        self.assertEqual(
            win._fp_consistency.get_tooltip_text(),
            "Top-candidate agreement across ranked rounds. This is descriptive only and does not combine probabilities or strengthen identity evidence.",
        )
        self.assertNotIn("Bank-First", win._fp_found.get_text())
        self.assertNotIn("75%", win._fp_found.get_text())
        self.assertEqual(win._evidence_label(parsed()), "Complete")
        complete = parsed([scored_round(1), scored_round(2)])
        found, limits, next_step = win._detection_reading(complete)
        self.assertNotIn("requested rounds produced", limits)
        self.assertIs(win._fp_finding_box.get_first_child(), win._fp_model)
        self.assertIs(win._fp_model.get_next_sibling(), win._fp_answer)
        self.assertIs(win._fp_answer.get_next_sibling(), win._fp_caveat)
        self.assertIs(win._fp_caveat.get_next_sibling(), win._fp_problem_box)
        self.assertIs(win._fp_problem_box.get_next_sibling(), win._fp_details_expander)
        details = win._fp_details_expander.get_child()
        self.assertIs(details.get_first_child(), win._fp_help_label)
        self.assertIs(win._fp_help_label.get_next_sibling(), win._fp_probability_reason)
        self.assertIs(win._fp_probability_reason.get_next_sibling(), win._fp_found)
        self.assertIs(win._fp_found.get_next_sibling(), win._fp_consistency)
        self.assertIs(win._fp_consistency.get_next_sibling(), win._fp_limits)
        self.assertIs(win._fp_limits.get_next_sibling(), win._fp_next)
        self.assertIsNone(win._fp_next.get_next_sibling())
        self.assertNotIn("fingerprints", win._result_panes_by_mode)
        win._on_detection_selected(win._fp_list, None)
        self.assertFalse(win._fp_finding_box.get_visible())
        self.assertEqual(win._fp_consistency.get_text(), "")
        self.assertEqual(win._fp_model.get_text(), "")
        self.assertEqual(win._fp_answer.get_text(), "")
        self.assertEqual(win._fp_caveat.get_text(), "")
        self.assertTrue(win._fp_next.get_visible())

    def test_cross_round_consistency_wording(self):
        win = self.ready_window(mode="fingerprints")
        self.assertEqual(
            win._cross_round_consistency(parsed([])),
            "Cross-round consistency: unavailable — no ranked round had an identified candidate.",
        )
        self.assertEqual(
            win._cross_round_consistency(parsed([scored_round(1), no_score_round(2)])),
            "Cross-round consistency: unavailable — needs at least two ranked rounds with an identified candidate (1 available).",
        )
        self.assertEqual(
            win._cross_round_consistency(parsed([scored_round(1), scored_round(2)])),
            "Cross-round consistency: consistent — Bank-First led all 2 ranked rounds with an identified candidate.",
        )
        second = scored_round(2)
        second["analysis"]["results"][0].update(model="bank-second", display_name="Bank-Second")
        self.assertEqual(
            win._cross_round_consistency(parsed([scored_round(1), second, scored_round(3)])),
            "Cross-round consistency: mixed — Bank-First led rounds 1 and 3; Bank-Second led round 2.",
        )

    def test_unusable_and_incomplete_rankings_never_leak_raw_probability(self):
        win = self.ready_window(mode="fingerprints")
        partial = scored_round(label="Partial sample ranking")
        partial["analysis"]["used_outputs"] = 1
        cases = (
            (parsed([partial]),
             "Possible match: Bank-First",
             "No percentage: only some replies in this round were valid. This compares only "
             "the installed library and does not verify identity.",
             "No percentage because only 1 of 3 replies in that round were valid."),
            (parsed([scored_round(label="Uncalibrated ranking")]),
             "Possible match: Bank-First",
             "No percentage: the library could not calculate one from this round's scores. "
             "This compares only the installed library and does not verify identity.",
             "No percentage because the library could not calculate one from this round's scores."),
            (parsed([scored_round(label="Not like a language model reply")]),
             "No usable model match",
             "The replies did not look like normal model output. This does not verify the "
             "endpoint's identity.",
             "No percentage because the replies did not look like normal model output."),
            (parsed([]),
             "No model match could be scored from these replies",
             "Check that the endpoint returns usable replies, then try again.",
             "No percentage because no round produced a usable ranking."),
        )
        for result, answer, caveat, reason in cases:
            with self.subTest(status=result.evidence_status):
                self.render_detection(win, result)
                self.assertEqual(win._fp_answer.get_text(), answer)
                self.assertEqual(win._fp_caveat.get_text(), caveat)
                self.assertEqual(win._fp_probability_reason.get_text(), reason)
                self.assertTrue(win._fp_probability_reason.get_visible())
                self.assertNotIn(
                    "%",
                    " ".join((
                        win._fp_answer.get_text(),
                        win._fp_caveat.get_text(),
                        win._fp_found.get_text(),
                        win._fp_limits.get_text(),
                        win._fp_next.get_text(),
                    )),
                )
                if result.evidence_status == "No identified reply":
                    self.assertNotIn("Bank-First", win._fp_answer.get_text())
                    row = win._fp_list.get_row_at_index(0).get_child()
                    self.assertEqual(row.get_child_at(2, 0).get_text(), window.DASH)
                    self.assertEqual(row.get_child_at(3, 0).get_text(), "Not usable yet")

    def test_failure_answer_plain_cause_and_raw_error_only_in_technical_details(self):
        win = self.ready_window(mode="fingerprints")
        result = parsed([no_score_round(1, "HTTP 401: denied")], cancelled=True)
        detail = self.render_detection(win, result)
        self.assertEqual(win._fp_model.get_text(), "Model: selected-model")
        self.assertEqual(win._fp_answer.get_text(), "No result this time")
        self.assertEqual(
            win._fp_caveat.get_text(),
            "Nothing was ranked for this model. Check the key and access in Setup, "
            "then choose Replace results and run.",
        )
        self.assertEqual(win._fp_problem_heading.get_text(), "What went wrong")
        self.assertEqual(
            win._fp_failures.get_text(),
            "The service rejected the API key or its permissions.\n"
            "Detection was stopped; completed replies are kept.",
        )
        self.assertEqual(win._fp_failures.get_text().count("The service rejected"), 1)
        self.assertEqual(win._fp_next.get_text(), "")
        self.assertFalse(win._fp_next.get_visible())
        self.assertNotIn("HTTP 401", win._fp_answer.get_text())
        self.assertNotIn("HTTP 401", win._fp_failures.get_text())
        self.assertNotIn("HTTP 401", win._fp_caveat.get_text())
        self.assertNotIn("see What went wrong", win._fp_caveat.get_text())
        self.assertNotIn("Completed evidence is kept", win._fp_caveat.get_text())
        self.assertIn("HTTP 401: denied", detail)
        self.assertIn("Detection was stopped; completed rounds are retained.", detail)
        self.assertTrue(win._fp_problem_box.get_visible())
        self.assertTrue(win._fp_failures.get_visible())
        self.assertNotIn(win._fp_technical, self.ancestors(win._fp_failures))
        self.assertIn(win._fp_finding_box, self.ancestors(win._fp_failures))
        self.assertNotIn(win._fp_details_expander, self.ancestors(win._fp_failures))

    def test_stopped_without_result_and_no_ranking_answers(self):
        win = self.ready_window(mode="fingerprints")
        stopped = parsed([], cancelled=True)
        self.render_detection(win, stopped)
        self.assertEqual(win._fp_answer.get_text(),
                         "Detection was stopped before a model could be identified")
        self.assertEqual(
            win._fp_caveat.get_text(),
            "Nothing was ranked for this model. Choose Replace results and run to try again.",
        )
        self.assertNotIn("Completed evidence is kept", win._fp_caveat.get_text())
        self.assertFalse(win._fp_problem_box.get_visible())
        self.assertFalse(win._fp_failures.get_visible())
        self.assertEqual(win._fp_failures.get_text(), "")
        self.assertEqual(win._fp_next.get_text(), "")
        self.assertFalse(win._fp_next.get_visible())
        unknown = replace(parsed([]), error="socket closed")
        self.render_detection(win, unknown)
        self.assertEqual(win._fp_answer.get_text(), "No result this time")
        self.assertEqual(
            win._fp_caveat.get_text(),
            "Nothing was ranked for this model. Review Technical details, fix the cause, "
            "then choose Replace results and run.",
        )
        self.assertIn("Some detection work failed without a reported cause.",
                      win._fp_failures.get_text())
        self.assertIn("Error: socket closed", self.buffer_text(win._fp_detail_buffer))
        self.assertNotIn("socket closed", win._fp_failures.get_text())
        self.assertNotIn("socket closed", win._fp_answer.get_text())
        self.assertEqual(win._fp_next.get_text(), "")
        self.assertFalse(win._fp_next.get_visible())

    def test_rate_limited_failed_card_shows_one_cause_and_one_next_step(self):
        win = self.ready_window(mode="fingerprints")
        result = replace(parsed([no_score_round(1, "HTTP 429: busy")]), model="slow-model")
        self.render_detection(win, result)
        self.assertEqual(win._fp_model.get_text(), "Model: slow-model")
        self.assertEqual(win._fp_answer.get_text(), "No result this time")
        self.assertEqual(
            win._fp_caveat.get_text(),
            "Nothing was ranked for this model. Wait, then choose Replace results and run.",
        )
        self.assertEqual(
            win._fp_failures.get_text(),
            "The service is limiting requests.",
        )
        self.assertTrue(win._fp_problem_box.get_visible())
        self.assertEqual(win._fp_next.get_text(), "")
        self.assertFalse(win._fp_next.get_visible())

    def test_responses_protocol_hint_is_included_in_failed_no_rank_caveat(self):
        win = self.ready_window(mode="fingerprints")
        win._capture_snapshot(
            "fingerprints", "https://first.test/v1", ["selected-model"], (("Protocol", "Responses"),)
        )
        result = parsed([no_score_round(1, "HTTP 404: missing path")])
        self.render_detection(win, result)
        self.assertEqual(
            win._fp_caveat.get_text(),
            "Nothing was ranked for this model. Check the Base URL and Protocol in Setup, "
            "then choose Replace results and run. If this endpoint does not support Responses, "
            "change Protocol to Chat Completions in Setup, then choose Replace results and run.",
        )
        self.assertEqual(win._fp_next.get_text(), "")
        self.assertFalse(win._fp_next.get_visible())

    def test_long_unbroken_model_id_wraps_in_card_at_compact_width(self):
        win = self.ready_window(mode="fingerprints")
        model = "model-" + "x" * 140
        result = replace(parsed([no_score_round(1, "HTTP 429: busy")]), model=model)
        win._detection_results = [result]
        win._rebuild_fingerprints()
        row = win._fp_list.get_row_at_index(0)
        win._on_detection_selected(win._fp_list, row)
        win._stack.set_visible_child_name("fingerprints")
        win.set_default_size(820, 600)
        win.present()
        self.pump_until(
            lambda: win.get_width() == 820 and win.get_height() == 600
            and win._fp_model.get_mapped(),
            "compact finding allocation",
        )
        self.assertEqual(win._fp_model.get_text(), f"Model: {model}")
        self.assertEqual(win._fp_model.get_wrap_mode(), Pango.WrapMode.WORD_CHAR)
        self.assertGreater(win._fp_model.get_layout().get_line_count(), 1)
        self.assertLessEqual(win._fp_model.get_width(), win._fp_page_scroll.get_width())

    def test_selection_announcement_includes_model_name(self):
        win = self.ready_window(mode="fingerprints")
        result = replace(parsed(), model="named-model")
        win._detection_results = [result]
        win._rebuild_fingerprints()
        row = win._fp_list.get_row_at_index(0)
        win._fp_list.select_row(row)
        with mock.patch.object(win._fp_finding_box, "get_mapped", return_value=True), \
                mock.patch.object(win, "_announce_status") as announce:
            win._on_detection_selected(win._fp_list, row)
        announce.assert_called_once_with(
            "named-model: Likely Bank-First — 75% within the installed library. "
            "Within the installed library only; this does not verify the endpoint's identity."
        )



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
        self.assertIsNone(self.find_label(dialog.get_child(), "Changes from the original test"))
        self.assertIsInstance(dialog.current_preview, Gtk.Label)
        self.assertNotIn("Setting", self.preview_text(dialog))
        self.assertNotIn("Full prompt", self.preview_text(dialog))
        self.assertFalse(dialog.prompts_expander.get_expanded())
        self.assertEqual(dialog.cancel_button.get_parent().get_halign(), Gtk.Align.END)
        for value in ("Connection: Profile [redacted]", "Endpoint: https://first.test/v1", "Protocol: Responses",
                      "Models: model-a, hidden-[redacted]", "Full prompt\nSecond line [redacted]",
                      "Runs per model: 3", "Max reply length (tokens): 512",
                      "Stop if no data arrives (s): 25.0", "Maximum time per run (s): 90.0",
                      "Ask for reported token counts: Enabled"):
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
        win._detection_stall_spin.set_value(75)
        dialog = self.open_replacement(win)
        text = dialog.current_settings.get_text()
        for value in ("Rounds: 4", "Response wait limit (s): 45",
                      "Stop if no data arrives (s): 75", "Samples per round: 3",
                      "Parallel responses: 1", "Update check: Disabled"):
            self.assertIn(value, text)
        self.assertNotIn("Prompt:", text)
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

    def test_changed_connection_cannot_accept_old_review(self):
        for field in ("base_url", "protocol", "profile"):
            with self.subTest(field=field):
                win = self.ready_window()
                record = RunRecord("model-a", 1, stream_result())
                win._records = [record]
                win._capture_snapshot("latency", "https://first.test/v1", ["model-a"],
                                      win._current_test_settings("latency"))
                snapshot = win._snapshots["latency"]
                dialog = self.open_replacement(win)
                if field == "base_url":
                    win._base_entry.set_text("https://changed.test/v1")
                elif field == "protocol":
                    win._protocol_dropdown.set_selected(1)
                else:
                    win._profile_dropdown.set_selected(1)
                with mock.patch.object(win, "_begin_selected_test") as start:
                    self.answer_replacement(dialog, True)
                start.assert_not_called()
                self.assertEqual(win._records, [record])
                self.assertIs(win._snapshots["latency"], snapshot)
                self.assertIsNone(win._replacement_dialog)
                self.assertFalse(win._replacement_pending)
                win.destroy()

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

    def test_changed_settings_preview_starts_without_selected_text(self):
        win = self.ready_window()
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._capture_snapshot(
            "latency", "https://old.test/v1", ["old-model"], (("Prompt", "Old prompt"),)
        )
        dialog = self.open_replacement(win)
        self.assertIsInstance(dialog.current_preview, Gtk.Grid)
        labels = [
            label for label in self.descendants(dialog.current_preview)
            if isinstance(label, Gtk.Label) and label.get_selectable()
        ]
        self.assertTrue(labels)
        for label in labels:
            self.assertFalse(label.get_selection_bounds()[0])
        self.pump_until(
            lambda: all(not label.get_selection_bounds()[0] for label in labels),
            "preview selection cleared",
        )
        self.assertIs(dialog.get_focus(), dialog.cancel_button)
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
class RemainingCritiqueRegressionTests(UITestCase):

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
        for count, mode, key in ((0, "latency", "key"),
                                 (2, "latency", "key"),
                                 (40, "latency", "key"),
                                 (2, "fingerprints", None)):
            with self.subTest(count=count, mode=mode):
                win = self.ready_window(mode=mode, key=key)
                win._rebuild_models(["long-model-" + "x" * 120 + str(index) for index in range(count)])
                win.set_default_size(820, 600)
                win.present()
                self.pump_until(lambda: win.get_width() == 820 and win.get_height() == 600
                                and all(self.is_reachable(widget, win) for widget in (win._start_button, win._start_hint)),
                                "settled compact Setup allocation")
                for widget in (win._start_button, win._start_hint):
                    self.assert_reachable(widget, win)
                self.assertTrue(win._start_hint.get_wrap())
                horizontal = win._setup_scroller.get_hadjustment()
                self.assertLessEqual(horizontal.get_upper(), horizontal.get_page_size())
                if key is None:
                    self.assertTrue(win._connection_expander.get_expanded())
                    self.assertEqual(win._start_requirement(), KEY_REQUIRED)
                if count:
                    win._show_setup_step("models")
                    self.assertTrue(win._models_expander.get_expanded())
                    win._model_checkboxes[0].set_active(True)
                    self.assertIn(win._model_checkboxes[0].get_label(), win._checked_models())
                    models_adjustment = win._models_scroll.get_vadjustment()
                    if count == 40:
                        self.pump_until(
                            lambda: models_adjustment.get_upper() > models_adjustment.get_page_size(),
                            "model list overflow",
                        )
                        models_adjustment.set_value(models_adjustment.get_upper() - models_adjustment.get_page_size())
                        self.pump_until(lambda: self.is_reachable(win._model_rows[-1], win._models_scroll),
                                        "last model recovery")
                        self.assert_reachable(win._model_rows[-1], win._models_scroll)
                win._show_setup_step("start")
                self.assertTrue(win._start_expander.get_expanded())
                self.pump_until(win._test_stack.get_mapped,
                                "setup settings allocated")
                label_text = "Prompt" if mode == "latency" else "Response wait limit (s)"
                settings = self.find_label(win._test_stack.get_visible_child(), label_text)
                self.assertIsNotNone(settings)
                adjustment = win._setup_scroller.get_vadjustment()
                adjustment.set_value(adjustment.get_upper() - adjustment.get_page_size())
                self.pump_until(lambda: self.is_reachable(settings, win._setup_scroller),
                                "Setup settings scroll recovery")
                self.assert_reachable(settings, win._setup_scroller)
                adjustment.set_value(0)
                win.destroy()

    def test_setup_overflow_hint_disappears_at_scroll_end(self):
        win = self.ready_window()
        self.assertEqual(win._setup_scroller.get_policy(), (Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC))
        self.assertFalse(win._setup_scroller.get_overlay_scrolling())
        self.assertFalse(hasattr(win, "_setup_more_hint"))
        win._show_setup_step("connection")
        win.set_default_size(820, 600)
        win.present()
        self.pump_until(lambda: win.get_width() == 820 and win.get_height() == 600,
                        "Setup viewport size")
        adjustment = win._setup_scroller.get_vadjustment()
        self.assertGreaterEqual(adjustment.get_upper(), adjustment.get_page_size())

    def test_speed_recovery_avoids_http_codes_and_preserves_protocol_hint(self):
        win = self.ready_window()
        win._selected_models = ["model-a"]
        for status, expected in ((401, "rejected the API key"), (403, "rejected the API key"),
                                 (429, "limiting requests"), (500, "server error"),
                                 (503, "server error"), (404, "request path"),
                                 (400, "rejected the request"),
                                 (None, "before a response arrived")):
            with self.subTest(status=status):
                win._records = [RunRecord("model-a", 1, stream_result("error", http_status=status, error="provider failure"))]
                win._rebuild_results()
                win._render_detail("model-a")
                self.assertIn("Next:", win._speed_interpretation.get_text())
                self.assertIn(expected, win._speed_interpretation.get_text())
                self.assertNotIn("provider failure", win._detail_label.get_text())
                self.assertIn(window._plain_speed_failure(win._records[0].result),
                              win._detail_label.get_text())
                self.assertIn("provider failure", win._speed_technical_label.get_text())
        for statuses, expected in (((429, 500, 401), "rejected the API key"),
                                   ((500, 429), "limiting requests"),
                                   ((404, 500), "server error"),
                                   ((400, 404), "request path")):
            with self.subTest(statuses=statuses):
                records = [RunRecord("model-a", index, stream_result("error", http_status=status))
                           for index, status in enumerate(statuses, 1)]
                self.assertIn(expected, win._speed_recovery(records))
        win._capture_snapshot("latency", "https://first.test/v1", ["model-a"], (("Protocol", "Responses"),))
        win._records = [RunRecord("model-a", 1, stream_result("error", http_status=400, error="HTTP 400"))]
        win._rebuild_results()
        win._render_detail("model-a")
        interpretation = win._speed_interpretation.get_text()
        self.assertIn("rejected the request", interpretation)
        self.assertNotIn("(404)", interpretation)
        self.assertNotIn("(400)", interpretation)
        self.assertIn("If this endpoint does not support Responses, change Protocol to Chat Completions in Setup, then choose Replace results and run.", interpretation)

    def test_stop_visibility_and_workflow_titles_cover_every_work_state(self):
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
                for mode in ("latency", "fingerprints"):
                    win._show_result_state(mode, True, True)
                    win._show_result_state(mode, True, False)
                pages = win._stack.get_pages()
                self.assertEqual([pages.get_item(index).get_title() for index in range(pages.get_n_items())],
                                 ["Setup", "Fingerprint results", "Speed comparison results"])
        win._fetching = win._replacement_pending = win._queue_active = False

    def test_collapsed_and_expanded_connection_summary_share_safe_accessibility(self):
        win = self.ready_window(key="private-key")
        win._base_entry.set_text("https://user:pass@first.test/v1?token=secret#fragment")
        for warning in (None, "Keyring unavailable"):
            win._key_warning = warning
            win._show_key_status()
            for expanded in (False, True):
                with self.subTest(warning=warning, expanded=expanded), self.accessible_calls() as calls:
                    if expanded:
                        win._show_setup_step("connection")
                    else:
                        win._show_setup_step("models")
                    self.assertEqual(win._connection_expander.get_expanded(), expanded)
                    win._refresh_connection_summary()
                    text = win._connection_summary.get_text()
                    self.assertIn("https://first.test/v1", text)
                    self.assertNotIn("Chat Completions", text)
                    if expanded:
                        self.assertNotIn(win._key_status.get_text(), text)
                        self.assertFalse(win._connection_summary.get_visible())
                    else:
                        self.assertIn(win._key_status.get_text(), text)
                        self.assertTrue(win._connection_summary.get_visible())
                    self.assertEqual(win._connection_summary.get_tooltip_text(), text)
                    for widget in (win._connection_summary, win._connection_expander):
                        self.assertEqual(self.accessible_value(calls, widget, Gtk.AccessibleProperty.DESCRIPTION), text)
                    for secret in ("private-key", "user:pass", "token=secret", "#fragment"):
                        self.assertNotIn(secret, text)
        win._key_warning = None
        win._protocol_dropdown.set_selected(1)
        win._refresh_connection_summary()
        self.assertIn("Responses", win._connection_summary.get_text())
        win._protocol_dropdown.set_selected(0)
        win._test_type.set_selected(0)
        win._keys.clear()
        win._show_key_status()
        win._show_setup_step("models")
        self.assertIn("Required for fingerprint detection", win._connection_summary.get_text())
        win._show_setup_step("connection")
        self.assertNotIn("Required for fingerprint detection", win._connection_summary.get_text())

    def test_speed_runs_complete_partial_zero_failed_cancelled_and_frozen(self):
        cases = (((), 0, 0, 5, "Not run"),
                 (("ok", "error"), 1, 1, 3, "1 of 5 worked"),
                 (("error",) * 5, 0, 5, 0, "All 5 failed"),
                 (("ok",) * 5, 5, 0, 0, "All 5 worked"),
                 (("ok", "cancelled"), 1, 0, 3, "1 of 5 worked"))
        for statuses, successful, failed, unrun, expected in cases:
            with self.subTest(statuses=statuses):
                win = self.ready_window()
                win._selected_models = ["model-a"]
                win._capture_snapshot("latency", "https://first.test/v1", ["model-a"],
                                      (("Protocol", "Chat Completions"), ("Runs per model", 5)))
                snapshot = win._snapshots["latency"]
                win._records = [RunRecord("model-a", index, stream_result(status, error="provider failure" if status == "error" else None))
                                for index, status in enumerate(statuses, 1)]
                stopped = max(0, len(statuses) - successful - failed)
                with self.accessible_calls() as calls:
                    win._rebuild_results()
                row = win._result_rows["model-a"]
                self.assertEqual(row.get_child().get_child_at(1, 0).get_text(), expected)
                accessible = self.accessible_value(calls, row, Gtk.AccessibleProperty.LABEL)
                for value in (f"Run results: {expected}",
                              f"Successful runs: {successful} of 5 planned",
                              f"Attempted: {len(statuses)}", f"Failed: {failed}",
                              f"Stopped: {stopped}", f"Not run: {unrun}",
                              "Starts answering:", "Total time:", "Answer speed:",
                              "(lower is faster)", "(higher is faster)"):
                    self.assertIn(value, accessible)
                win._render_detail("model-a")
                interpretation = win._speed_interpretation.get_text()
                if not statuses:
                    self.assertEqual(interpretation, "No runs have finished yet. 5 runs planned.")
                elif not successful:
                    self.assertIn("All 5 runs failed.", interpretation)
                    self.assertIn("Next: the request failed before a response arrived.", interpretation)
                else:
                    if successful == 5:
                        expected_lead = "All 5 runs worked."
                    else:
                        parts = [f"{successful} of 5 runs worked"]
                        if failed:
                            parts.append(f"{failed} failed")
                        if stopped:
                            parts.append(f"{stopped} stopped")
                        if unrun:
                            parts.append(f"{unrun} not run")
                        expected_lead = "; ".join(parts) + "."
                    self.assertTrue(interpretation.startswith(expected_lead), interpretation)
                    self.assertIn("Typical start: 0.10 s; total time: 0.5 s; "
                                  "answer speed: about 6 pieces/s.", interpretation)
                self.assertEqual(win._speed_run_details.get_visible(), bool(statuses))
                detail = win._detail_label.get_text()
                technical = win._speed_technical_label.get_text()
                report = win._result_report("latency")
                for index, status in enumerate(statuses, 1):
                    human = {"ok": "Worked", "error": "Failed", "cancelled": "Cancelled"}[status]
                    self.assertIn(f"Run {index}: {human}", report)
                    self.assertIn(f"Run {index}: {human}", technical)
                if "ok" in statuses:
                    self.assertIn("worked — started answering after 0.10 s; finished in 0.5 s.", detail)
                if "error" in statuses and statuses.count("error") == 1:
                    self.assertIn("Run 2: failed — the request failed before a reply finished. Took 0.5 s.", detail)
                elif "error" in statuses:
                    self.assertIn("Runs 1–5 failed — the request failed before a reply finished. Each took 0.5 s.", detail)
                if "cancelled" in statuses:
                    self.assertIn("Run 2: stopped before finishing. Took 0.5 s.", detail)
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
            copy_label = "Copy speed report" if mode == "latency" else "Copy fingerprint report"
            self.assertEqual([button.get_label() for button in buttons],
                             ["Replace results and run", "Change models", "Back to Setup", copy_label])
            self.assertTrue(run.has_css_class("destructive-action"))
            error_color = win._theme_color("error_color")
            if error_color is not None:
                self.assertIn("button.destructive-action", win._selection_provider.to_string())
            self.assertFalse(back.has_css_class("suggested-action"))
            self.assertFalse(change.has_css_class("suggested-action"))
            self.assertFalse(copy.has_css_class("suggested-action"))
            self.assertEqual(
                win._session_notes[mode].get_text(),
                "Results stay in this window only. Copy the report to keep them.",
            )
            self.assertIn("extra service details", copy.get_tooltip_text())
            self.assertNotIn("metadata", copy.get_tooltip_text())
            row = run.get_parent()
            self.assertTrue(all(button.get_parent() is row for button in buttons))
            self.assertIs(row.get_first_child(), copy)
            self.assertIs(copy.get_next_sibling(), win._copy_feedback[mode])
            self.assertIs(win._copy_feedback[mode].get_next_sibling(), change)
            if mode == "latency":
                page = win._stack.get_child_by_name("results")
                children = []
                child = page.get_first_child()
                while child is not None:
                    children.append(child)
                    child = child.get_next_sibling()
                stack = win._results_content_stack
                self.assertLess(children.index(stack), children.index(win._provenance[mode][0]))
                self.assertLess(children.index(win._provenance[mode][0]), children.index(row))
                self.assertIs(win._session_notes[mode].get_next_sibling(), row)
                separator = win._context_separators[mode]
                self.assertTrue(separator.get_visible())
                self.assertIs(separator.get_next_sibling(), win._provenance[mode][0])
            else:
                content = win._result_contents["fingerprints"]
                self.assertIs(row.get_parent(), content)
                self.assertIs(win._session_notes[mode].get_next_sibling(), row)
                order = []
                child = content.get_first_child()
                while child is not None:
                    order.append(child)
                    child = child.get_next_sibling()
                self.assertLess(order.index(win._fp_technical), order.index(win._provenance[mode][0]))
                self.assertLess(order.index(win._provenance[mode][0]), order.index(row))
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
        self.assertIsInstance(dialog.current_preview, Gtk.Label)
        self.assertEqual(dialog.current_preview.get_text(), "Setup matches the original test.")
        self.assertIsInstance(next(widget for widget in self.ancestors(dialog.current_preview)
                                   if isinstance(widget, Gtk.ScrolledWindow)), Gtk.ScrolledWindow)
        self.assertIn("Setup matches the original test.", self.preview_text(dialog))
        self.assertIsNone(self.find_label(dialog.get_child(), "Changes from the original test"))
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





@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class SetupOverhaulRegressionTests(UITestCase):
    def test_setup_accordion_keeps_one_step_expanded_and_chooses_default(self):
        profiles = make_profiles()
        state = FakeState(profiles, LastConfig(profile_id=profiles[0].id, test_type="fingerprints"))
        _app, win = self.patched_window(state)
        self.assertEqual(win._setup_step, "models")
        self.assertTrue(win._models_expander.get_expanded())
        win._handle_keys_loaded(({}, None))
        self.assertEqual(win._setup_step, "connection")
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertEqual(win._default_setup_step(), "connection")
        win._test_type.set_selected(1)
        self.assertEqual(win._default_setup_step(), "models")
        win._rebuild_models(["model-a"])
        win._model_checkboxes[0].set_active(True)
        self.assertEqual(win._default_setup_step(), "start")
        steps = (
            ("connection", win._connection_expander),
            ("models", win._models_expander),
            ("start", win._start_expander),
        )
        for index, (step_key, expander) in enumerate(steps):
            win._show_setup_step(step_key)
            self.assertEqual(win._setup_step, step_key)
            self.assertEqual(
                [key for key, widget in steps if widget.get_expanded()],
                [step_key],
            )
            expander.set_expanded(False)
            self.assertFalse(expander.get_expanded())
            self.assertEqual(
                [key for key, widget in steps if widget.get_expanded()],
                [],
            )
            self.assertTrue(win._connection_summary.get_visible())
            self.assertTrue(win._models_summary.get_visible())
            self.assertTrue(win._start_step_summary.get_visible())
            other_key, other = steps[(index + 1) % len(steps)]
            other.set_expanded(True)
            self.assertEqual(
                [key for key, widget in steps if widget.get_expanded()],
                [other_key],
            )
            self.assertEqual(win._setup_step, other_key)
        win.destroy()

    def test_start_summary_tracks_library_rounds_prompt_and_visibility(self):
        win = self.ready_window(mode="fingerprints")
        self.assertTrue(win._start_step_summary.get_visible())
        win._bank_installed = InstalledBank("1.2.3", "2026-12-03T19:16:16.149Z", 42)
        win._refresh_bank_status()
        self.assertEqual(
            win._start_step_summary.get_text(),
            "Fingerprint detection · 1 round · Response wait limit: 120 s · library 42 models",
        )
        win._rounds_spin.set_value(3)
        win._detection_timeout_spin.set_value(45)
        self.assertEqual(
            win._start_step_summary.get_text(),
            "Fingerprint detection · 3 rounds · Response wait limit: 45 s · library 42 models",
        )
        win._show_setup_step("start")
        self.assertFalse(win._start_step_summary.get_visible())
        self.assertEqual(
            win._start_step_summary.get_text(),
            "Fingerprint detection · 3 rounds · Response wait limit: 45 s · library 42 models",
        )
        win._show_setup_step("models")
        self.assertTrue(win._start_step_summary.get_visible())

        speed = self.ready_window(mode="latency", prompt="Custom prompt")
        self.assertTrue(speed._start_step_summary.get_visible())
        self.assertEqual(
            speed._start_step_summary.get_text(),
            "Speed comparison · 5 runs · custom prompt",
        )
        speed._prompt_view.get_buffer().set_text(DEFAULT_PROMPT)
        self.assertEqual(
            speed._start_step_summary.get_text(),
            "Speed comparison · 5 runs · default prompt",
        )
        speed._prompt_view.get_buffer().set_text("")
        self.assertEqual(
            speed._start_step_summary.get_text(),
            "Speed comparison · 5 runs · no prompt yet",
        )
        win.destroy()
        speed.destroy()

    def test_focus_requirement_opens_steps_and_announces_validation_once(self):
        win = self.ready_window(mode="fingerprints", key=None)
        win._show_setup_step("start")
        self.assertFalse(win._connection_expander.get_expanded())
        with mock.patch.object(win._key_entry, "grab_focus") as focus, \
                mock.patch.object(win, "_announce_status") as announce:
            win._focus_requirement()
        focus.assert_called_once()
        announce.assert_called_once_with(KEY_REQUIRED)
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertFalse(win._start_expander.get_expanded())

        models = self.ready_window(mode="latency")
        for box in models._model_checkboxes:
            box.set_active(False)
        models._show_setup_step("start")
        with mock.patch.object(models._model_checkboxes[0], "grab_focus") as focus, \
                mock.patch.object(models, "_announce_status") as announce:
            models._focus_requirement()
        focus.assert_called_once()
        announce.assert_called_once_with(NO_MODELS)
        self.assertTrue(models._models_expander.get_expanded())
        self.assertFalse(models._start_expander.get_expanded())

        prompt = self.ready_window(mode="latency", prompt="")
        with mock.patch.object(prompt._prompt_view, "grab_focus") as focus, \
                mock.patch.object(prompt, "_announce_status") as announce:
            prompt._focus_requirement()
        focus.assert_called_once()
        announce.assert_called_once_with(NO_PROMPT)
        self.assertTrue(prompt._start_expander.get_expanded())
        win.destroy()
        models.destroy()
        prompt.destroy()

    def test_key_status_priority_forget_visibility_and_connection_recovery(self):
        win = self.ready_window(mode="fingerprints", key=None)
        profile = win._current_profile
        self.assertEqual(
            win._key_status.get_text(),
            "No saved key. Required for fingerprint detection.",
        )
        self.assertFalse(win._forget_button.get_visible())
        win._key_entry.set_text("typed-key")
        self.assertEqual(
            win._key_status.get_text(),
            "Key entered. It will be saved when you leave this field.",
        )
        self.assertTrue(win._forget_button.get_visible())
        win._key_warning = "Keyring unavailable"
        win._show_key_status()
        self.assertEqual(
            win._key_status.get_text(),
            "Keyring unavailable; keys are kept for this session only.",
        )
        win._key_entry.set_text("")
        win._show_key_status()
        self.assertEqual(
            win._key_status.get_text(),
            "Keyring unavailable; keys are kept for this session only. "
            "Required for fingerprint detection.",
        )
        self.assertFalse(win._forget_button.get_visible())
        win._key_warning = None
        win._keys[profile.id] = "stored-key"
        win._show_key_status()
        self.assertEqual(win._key_status.get_text(), "Key stored securely.")
        self.assertEqual(win._key_entry.get_property("placeholder-text"), "")
        self.assertEqual(
            win._key_entry.get_tooltip_text(),
            "Stored key. Enter a new key to replace it.",
        )
        self.assertTrue(win._forget_button.get_visible())
        win._show_setup_step("models")
        self.assertFalse(win._connection_expander.get_expanded())
        dialog_mock = mock.MagicMock()
        with mock.patch.object(window.Gtk, "AlertDialog", return_value=dialog_mock), \
                mock.patch.object(win._key_mutations, "clear") as clear:
            win._on_forget_key(win._forget_button)
            dialog_mock.set_message.assert_called_once_with("Forget API key?")
            choice = mock.Mock()
            choice.choose_finish.return_value = 1
            win._on_forget_key_choice(choice, None)
        clear.assert_called_once_with(profile.id)
        self.assertNotIn(profile.id, win._keys)
        self.assertTrue(win._connection_expander.get_expanded())
        self.assertEqual(win._key_entry.get_property("placeholder-text"), "")
        self.assertEqual(
            win._key_status.get_text(),
            "No saved key. Required for fingerprint detection.",
        )
        self.assertFalse(win._forget_button.get_visible())
        win.destroy()

    def test_fetch_spinner_cancel_filter_reset_and_models_height_clamp(self):
        win = self.ready_window()
        win.present()
        self.pump_until(win.get_mapped, "fetch test window mapped")
        scope = win._discovery_scope()
        win._handle_models_ok([DiscoveredModel("alpha"), DiscoveredModel("beta")], scope)
        win._model_checkboxes[0].set_active(True)
        selected = win._checked_models()
        with mock.patch.object(window.threading, "Thread"):
            win._on_fetch(win._fetch_button)
        self.pump_until(
            lambda: win._fetch_spinner.get_mapped()
            and win._fetch_spinner.get_width() > 0
            and win._fetch_spinner.get_height() > 0,
            "fetch spinner allocated",
        )
        self.assertGreater(win._fetch_spinner.get_width(), 0)
        self.assertGreater(win._fetch_spinner.get_height(), 0)
        self.assertTrue(win._fetch_spinner.get_visible())
        self.assertTrue(win._fetch_spinner.get_spinning())
        self.assertEqual(win._fetch_button.get_label(), "Fetching…")
        self.assertEqual(win._models_status.get_text(), "Fetching models…")
        self.assertTrue(win._cancel_fetch_button.get_visible())
        with mock.patch.object(win, "_announce_status") as announce, \
                mock.patch.object(win._fetch_button, "grab_focus"):
            win._cancel_fetch(win._cancel_fetch_button)
        announce.assert_called_once_with("Model fetch cancelled. Existing models are unchanged.")
        self.assertFalse(win._fetch_spinner.get_visible())
        self.assertFalse(win._fetch_spinner.get_spinning())
        self.assertEqual(win._fetch_button.get_label(), "_Fetch models")
        self.assertFalse(win._cancel_fetch_button.get_visible())
        self.assertEqual(win._checked_models(), selected)
        self.assertEqual([row.model_name for row in win._model_rows], ["alpha", "beta"])

        self.assertFalse(win._clear_filter_button.get_visible())
        win._search.set_text("zzz")
        win._apply_model_filter()
        self.assertEqual(win._models_placeholder_label.get_text(), NO_MATCH)
        self.assertTrue(win._clear_filter_button.get_visible())
        win._clear_filter_button.emit("clicked")
        self.assertEqual(win._search.get_text(), "")
        self.assertFalse(win._models_placeholder.get_visible())
        self.assertFalse(win._clear_filter_button.get_visible())
        self.assertEqual(win._checked_models(), selected)

        win._rebuild_models([])
        self.assertEqual(win._models_scroll.get_min_content_height(), 96)
        win._rebuild_models([f"model-{index}" for index in range(5)])
        with mock.patch.object(win._model_rows[0], "measure", return_value=(0, 30)):
            win._update_models_scroll_height()
        self.assertEqual(win._models_scroll.get_min_content_height(), 154)
        win._rebuild_models([f"model-{index}" for index in range(20)])
        with mock.patch.object(win._model_rows[0], "measure", return_value=(0, 30)):
            win._update_models_scroll_height()
        self.assertEqual(win._models_scroll.get_min_content_height(), 280)
        win.destroy()

    def test_setup_shortcuts_are_registered_guarded_and_in_tooltips(self):
        win = self.ready_window()
        app = win.get_application()
        self.assertEqual(app.get_accels_for_action("win.start-test"), ["<Control>Return"])
        self.assertEqual(app.get_accels_for_action("win.fetch-models"), ["<Shift><Control>f"])
        self.assertEqual(app.get_accels_for_action("win.focus-filter"), ["<Control>f"])
        start_shortcut = win._shortcut_label("start-test", "Ctrl+Enter")
        fetch_shortcut = win._shortcut_label("fetch-models", "Ctrl+Shift+F")
        filter_shortcut = win._shortcut_label("focus-filter", "Ctrl+F")
        self.assertIn(f"({start_shortcut})", win._start_button.get_tooltip_text())
        self.assertIn(f"({fetch_shortcut})", win._fetch_button.get_tooltip_text())
        self.assertIn(f"({filter_shortcut})", win._search.get_tooltip_text())

        with mock.patch.object(win, "_on_start") as start, \
                mock.patch.object(win, "_on_fetch") as fetch, \
                mock.patch.object(win._search, "grab_focus") as focus_search, \
                mock.patch.object(win, "_focus_models") as focus_models:
            win._activate_start_shortcut()
            win._activate_fetch_shortcut()
            win._activate_filter_shortcut()
        start.assert_called_once_with(win._start_button)
        fetch.assert_called_once_with(win._fetch_button)
        focus_search.assert_called_once()
        focus_models.assert_not_called()

        win._rebuild_models([])
        win._fetching = True
        win._update_controls()
        self.assertFalse(win._search.get_sensitive())
        with mock.patch.object(win, "_on_start") as start, \
                mock.patch.object(win, "_on_fetch") as fetch, \
                mock.patch.object(win._search, "grab_focus") as focus_search, \
                mock.patch.object(win, "_focus_models") as focus_models:
            win._activate_fetch_shortcut()
            win._activate_filter_shortcut()
        fetch.assert_not_called()
        focus_search.assert_not_called()
        focus_models.assert_called_once()
        win._fetching = False
        win._update_controls()

        win._stack.set_visible_child_name("results")
        with mock.patch.object(win, "_on_start") as start, \
                mock.patch.object(win, "_on_fetch") as fetch, \
                mock.patch.object(win._search, "grab_focus") as focus_search, \
                mock.patch.object(win, "_focus_models") as focus_models:
            win._activate_start_shortcut()
            win._activate_fetch_shortcut()
            win._activate_filter_shortcut()
        start.assert_not_called()
        fetch.assert_not_called()
        focus_search.assert_not_called()
        focus_models.assert_not_called()
        win.destroy()

    def test_manual_step_change_clears_delayed_fetch_focus(self) -> None:
        win = self.ready_window()
        win._show_setup_step("models")
        win._fetch_focus_hint = True
        win._watch_models_adjustment()
        win._start_expander.set_expanded(True)
        self.assertTrue(win._start_expander.get_expanded())
        self.assertEqual(win._setup_step, "start")
        self.assertFalse(win._fetch_focus_hint)
        self.assertEqual(win._models_adjust_handler, 0)
        with mock.patch.object(win._model_checkboxes[0], "grab_focus") as focus, \
                mock.patch.object(win, "_ensure_models_visible") as scroll:
            win._reveal_models()
            win._ensure_fetched_models_visible()
        focus.assert_not_called()
        scroll.assert_not_called()

        win._show_setup_step("models")
        win._fetch_focus_hint = True
        win._watch_models_adjustment()
        for box in win._model_checkboxes:
            box.set_active(False)
        win._focus_requirement()
        self.assertTrue(win._models_expander.get_expanded())
        self.assertFalse(win._fetch_focus_hint)
        self.assertEqual(win._models_adjust_handler, 0)
        win.destroy()

    def test_result_titles_stay_stable_across_work_states(self):
        win = self.ready_window()

        def titles():
            pages = win._stack.get_pages()
            return [pages.get_item(index).get_title() for index in range(pages.get_n_items())]

        expected = ["Setup", "Fingerprint results", "Speed comparison results"]
        self.assertEqual(titles(), expected)
        for mode in ("latency", "fingerprints"):
            for active, content in ((False, False), (True, False), (False, True)):
                win._queue_active = active
                if mode == "latency":
                    win._records = [RunRecord("model-a", 1, stream_result())] if content else []
                    win._rebuild_results()
                else:
                    win._detection_results = [parsed()] if content else []
                    win._rebuild_fingerprints()
                self.assertEqual(titles(), expected)
                win._stack.set_visible_child_name("results" if mode == "latency" else "fingerprints")
                self.assertEqual(titles(), expected)
                win._stack.set_visible_child_name("setup")
        win._queue_active = False
        win.destroy()

    def test_delete_connection_dialog_copy_buttons_and_confirmation(self):
        dialog = mock.MagicMock()
        with mock.patch.object(window.Gtk, "AlertDialog", return_value=dialog):
            win = self.ready_window()
            win._on_delete(win._delete_button)
        dialog.set_message.assert_called_once_with('Delete saved connection "First"?')
        dialog.set_detail.assert_called_once_with(
            "This removes the saved connection and its stored API key."
        )
        dialog.set_buttons.assert_called_once_with(["Cancel", "Delete connection"])
        dialog.set_cancel_button.assert_called_once_with(0)
        dialog.set_default_button.assert_called_once_with(0)
        dialog.choose.assert_called_once_with(win, None, win._on_delete_choice)

        profiles = make_profiles()
        single_dialog = mock.MagicMock()
        with mock.patch.object(window.Gtk, "AlertDialog", return_value=single_dialog):
            _app, single = self.patched_window(
                FakeState(profiles[:1], LastConfig(profile_id=profiles[0].id, test_type="latency"))
            )
            single._on_delete(single._delete_button)
        single_dialog.set_message.assert_called_once_with('Delete saved connection "First"?')
        single_dialog.set_detail.assert_called_once_with(
            "This removes the saved connection and its stored API key. "
            "A new empty connection will replace it."
        )
        single_dialog.set_buttons.assert_called_once_with(["Cancel", "Delete connection"])
        single_dialog.set_cancel_button.assert_called_once_with(0)
        single_dialog.set_default_button.assert_called_once_with(0)
        choice = mock.Mock()
        choice.choose_finish.return_value = 1
        single._on_delete_choice(choice, None)
        self.assertEqual(len(single._profiles), 1)
        self.assertNotEqual(single._profiles[0].id, "a" * 32)
        self.assertEqual(single._current_profile.id, single._profiles[0].id)
        self.assertEqual(single._current_profile.name, "")
        self.assertEqual(single._profile_dropdown.get_model().get_string(0), "Unnamed connection")
        self.assertFalse(single._delete_button.get_visible())
        win.destroy()
        single.destroy()

    def test_review_dialog_geometry_and_preview_spacing(self):
        win = self.ready_window(prompt="Original prompt")
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._capture_snapshot("latency", "https://first.test/v1", win._checked_models(),
                              win._current_test_settings("latency"))
        win._prompt_view.get_buffer().set_text("Changed prompt")
        win._rebuild_results()
        dialog = self.open_replacement(win)
        self.assertIsNotNone(dialog)
        outer = dialog.get_child()
        natural = outer.measure(Gtk.Orientation.VERTICAL, 680)[0]
        self.assertEqual(dialog.get_default_size(), (680, min(600, max(320, natural))))
        self.assertEqual(outer.get_orientation(), Gtk.Orientation.VERTICAL)
        self.assertEqual(outer.get_spacing(), 12)
        for side in ("top", "bottom", "start", "end"):
            self.assertEqual(getattr(outer, f"get_margin_{side}")(), 16)
        fields = dialog.current_expander.get_parent()
        self.assertEqual(fields.get_orientation(), Gtk.Orientation.VERTICAL)
        self.assertEqual(fields.get_spacing(), 16)
        self.assertEqual(fields.get_margin_top(), 4)
        self.assertEqual(fields.get_margin_bottom(), 4)
        grid = dialog.current_preview
        self.assertEqual(grid.get_column_spacing(), 16)
        self.assertEqual(grid.get_row_spacing(), 12)
        self.assertEqual(grid.get_margin_top(), 4)
        self.assertEqual(grid.get_margin_bottom(), 4)
        rows = list(self.review_rows(dialog))
        self.assertIn("Prompt", rows)
        prompt_row = 1 + rows.index("Prompt")
        for column in range(3):
            self.assertFalse(grid.get_child_at(column, prompt_row).get_selectable())
        dialog.cancel_button.emit("clicked")
        win.destroy()

@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class BankUpdateUITests(UITestCase):
    OLD = "0.0.1796327400986"
    NEW = "0.0.1797262339407"

    def start_check(self, win):
        win._cancel_bank_timer()
        win._bank_startup_check()
        session = win._bank_update_session
        win._drain_events()
        return session

    def updating_window(self, results=False):
        win = self.ready_window(mode="fingerprints")
        win._cancel_bank_timer()
        win._bank_update_button.emit("clicked")
        if results:
            win._detection_results = [parsed()]
            win._capture_snapshot("fingerprints", "https://first.test/v1", ["model-a"], win._current_test_settings("fingerprints"))
            win._rebuild_fingerprints()
        return win, win._bank_update_session

    def emit(self, win, session, kind, **fields):
        session.running = kind not in ("done", "current", "failed", "cleanup_failed", "available")
        session.emit(UpdateProgress(kind, **fields))
        win._drain_events()

    def test_button_sensitive_at_idle_and_starts_fresh_check_without_available(self):
        win = self.ready_window()
        win._cancel_bank_timer()
        self.assertEqual(win._bank_update_button.get_label(), "_Update library")
        self.assertTrue(win._bank_update_button.get_sensitive())
        self.assertIsNone(win._bank_update_session)
        win._bank_update_button.emit("clicked")
        session = win._bank_update_session
        self.assertIsNotNone(session)
        self.assertTrue(session.running)
        self.assertTrue(win._bank_update_active)
        self.assertFalse(win._bank_update_button.get_sensitive())

    def test_startup_timer_loading_accessibility_and_human_date(self):
        with self.accessible_calls() as calls, mock.patch.object(window.GLib, "timeout_add", return_value=0) as timer:
            win = self.ready_window()
        self.assertTrue(any(call.args[:2] == (1500, win._bank_startup_check) for call in timer.call_args_list))
        self.assertEqual(win._bank_status_label.get_text(), "Fingerprint library: loading…")
        self.assertTrue(win._bank_status_label.get_wrap())
        self.assertTrue(win._bank_status_label.get_selectable())
        self.assertFalse(win._bank_progress.get_visible())
        self.assertFalse(win._bank_update_button.has_css_class("suggested-action"))
        self.assertEqual(self.accessible_value(calls, win._bank_progress, Gtk.AccessibleProperty.LABEL),
                         "Fingerprint library update progress")
        self.start_check(win)
        status = win._bank_status_label.get_text()
        self.assertIn("Dec 3, 2026", status)
        self.assertIn("42 models", status)
        self.assertNotIn(self.OLD, status)
        self.assertNotIn("2026-12-03", status)
        self.assertEqual(
            win._bank_status_label.get_tooltip_text(),
            f"Fingerprint library version: {self.OLD}",
        )
        self.assertEqual(
            win._bank_technical_label.get_text(),
            f"Fingerprint library version: {self.OLD}.",
        )
        for copy in ("pnpm install", "lockfile"):
            self.assertNotIn(copy, win._bank_technical_label.get_text())
        win._bank_installed = InstalledBank(self.OLD, "not a timestamp", 7)
        win._refresh_bank_status()
        self.assertIn("Built unknown", win._bank_status_label.get_text())
        self.assertIn(self.OLD, win._bank_technical_label.get_text())

    def test_unavailable_detector_reads_bank_without_client(self):
        from llm_model_tester import fingerprint
        for reason in ("Node.js is not installed.", "Fingerprint detector script is missing."):
            with self.subTest(reason=reason):
                win = self.ready_window()
                win._cancel_bank_timer()
                factory = mock.Mock(side_effect=AssertionError("network client must not be created"))
                bank = InstalledBank(self.OLD, "2026-12-03T19:16:16.149Z", 42)
                with mock.patch.object(window, "detector_problem", return_value=reason), \
                        mock.patch.object(fingerprint, "installed_bank", return_value=bank), \
                        mock.patch.object(window, "FingerprintBankUpdateSession",
                            side_effect=lambda emit: FingerprintBankUpdateSession(emit, client_factory=factory)):
                    win._bank_startup_check()
                    self.pump_until(lambda: not win._bank_check_active, "local bank without detector")
                factory.assert_not_called()
                text = win._bank_status_label.get_text()
                self.assertIn(reason, text)
                self.assertIn("42 models", text)
                self.assertNotIn(self.OLD, text)
                self.assertNotIn("is current", text)
                self.assertIn(self.OLD, win._bank_status_label.get_tooltip_text())
                self.assertIn(self.OLD, win._bank_technical_label.get_text())

    def test_check_only_does_not_block_detection_and_update_refuses_queue(self):
        win = self.ready_window(mode="fingerprints")
        win._cancel_bank_timer()
        with mock.patch.object(FakeBankUpdateSession, "check_only"):
            win._bank_startup_check()
        self.assertTrue(win._bank_check_active)
        self.assertTrue(win._start_button.get_sensitive())
        with mock.patch.object(window, "FingerprintSession", FakeFingerprintSession):
            win._on_start(win._start_button)
        self.assertTrue(win._queue_active)
        check = win._bank_update_session
        self.emit(win, check, "available", installed_version=self.OLD, latest_version=self.NEW)
        text = win._bank_status_label.get_text()
        self.assertNotIn(self.NEW, text)
        self.assertIn("Choose Update library to install it", text)
        self.assertIn("Close other LLM Model Tester windows before updating", text)
        self.assertFalse(win._bank_update_button.get_sensitive())
        with mock.patch.object(window, "FingerprintBankUpdateSession") as session:
            win._on_bank_update(win._bank_update_button)
        session.assert_not_called()
        win._queue_active = False

    def test_update_guarded_during_replacement_close_review_and_fetch(self):
        win = self.ready_window()
        win._cancel_bank_timer()
        for state in ("_replacement_pending", "_fetching"):
            with self.subTest(state=state):
                setattr(win, state, True)
                win._update_controls()
                self.assertFalse(win._bank_update_button.get_sensitive())
                with mock.patch.object(window, "FingerprintBankUpdateSession") as session:
                    win._on_bank_update(win._bank_update_button)
                session.assert_not_called()
                setattr(win, state, False)
        win._records = [RunRecord("model-a", 1, stream_result())]
        win._on_close_request(win)
        with mock.patch.object(window, "FingerprintBankUpdateSession") as session:
            win._on_bank_update(win._bank_update_button)
        session.assert_not_called()
        self.assertFalse(win._bank_update_button.get_sensitive())

    def test_update_blocks_direct_detection_fetch_replacement_and_all_result_actions(self):
        win, session = self.updating_window(results=True)
        self.assertFalse(win._start_button.get_sensitive())
        self.assertFalse(win._fetch_button.get_sensitive())
        self.assertEqual(win._start_hint.get_text(), "Updating the fingerprint library. Wait for it to finish, then start detection.")
        win._base_entry.set_text("invalid")
        self.assertEqual(win._start_requirement(), "Updating the fingerprint library. Wait for it to finish, then start detection.")
        with mock.patch.object(win, "_commit_current_profile") as commit, \
                mock.patch.object(window, "FingerprintSession") as detector, \
                mock.patch.object(win, "get_clipboard") as clipboard:
            win._on_start(win._start_button)
            win._on_fetch(win._fetch_button)
            win._begin_selected_test()
            win._open_replacement("fingerprints", win._start_button)
            win._start_detection("https://first.test/v1", ["model-a"])
            for mode, page in (("fingerprints", "fingerprints"), ("latency", "results")):
                win._stack.set_visible_child_name(page)
                for action in ("run", "models", "setup", "copy"):
                    win._activate_result_shortcut(action)
                    if action != "copy":
                        win._result_action(mode, action)
                win._copy_result_report(mode)
                self.assertTrue(all(not button.get_sensitive() for button in win._result_actions[mode]))
            commit.assert_not_called()
            detector.assert_not_called()
            clipboard.assert_not_called()
        self.assertIsNone(win._replacement_dialog)
        self.emit(win, session, "downloading", percent=45)
        self.assertTrue(win._bank_progress.get_visible())
        self.assertAlmostEqual(win._bank_progress.get_fraction(), .45)
        self.assertIn("45%", win._bank_progress.get_text())

    def test_terminals_preserve_results_and_offer_only_valid_retry(self):
        win, session = self.updating_window(results=True)
        results = list(win._detection_results)
        with mock.patch.object(win, "_finish_close") as close:
            self.emit(win, session, "failed", message="Download interrupted")
        close.assert_not_called()
        self.assertEqual(win._detection_results, results)
        self.assertIn("Download interrupted", win._bank_status_label.get_text())
        self.assertNotIn("unchanged", win._bank_status_label.get_text())
        self.assertTrue(win._bank_update_button.get_sensitive())
        old_session = session
        win._on_bank_update(win._bank_update_button)
        self.assertIsNot(old_session, win._bank_update_session)
        warning = "New version is live; remove residual /tmp/owned-old and run pnpm install."
        self.emit(win, win._bank_update_session, "cleanup_failed", installed_version=self.NEW,
                  built_at="2026-12-14T00:00:00Z", models=44, message=warning)
        self.assertTrue(win._bank_status_label.get_text().endswith(warning))
        self.assertTrue(win._bank_update_button.get_sensitive())
        self.assertFalse(win._bank_progress.get_visible())

    def test_success_shows_new_bank_and_version_only_technical_details(self):
        win, session = self.updating_window()
        self.emit(win, session, "done", installed_version=self.NEW,
                  built_at="2026-12-14T00:00:00Z", models=44)
        text = win._bank_status_label.get_text()
        self.assertIn("Fingerprint library updated. The app is using the new library.", text)
        self.assertIn("44 models", text)
        self.assertNotIn(self.NEW, text)
        self.assertNotIn("pnpm install", text)
        self.assertEqual(
            win._bank_technical_label.get_text(),
            f"Fingerprint library version: {self.NEW}.",
        )
        for copy in ("pnpm install", "lockfile", "package manager"):
            self.assertNotIn(copy, win._bank_technical_label.get_text())
        self.assertIn(self.NEW, win._bank_status_label.get_tooltip_text())
        self.assertTrue(win._start_button.get_sensitive())
        self.assertFalse(win._bank_update_button.get_visible())

    def test_accepted_close_waits_for_cleanup_and_actually_closes(self):
        for results in (False, True):
            for phase in ("downloading", "installing"):
                with self.subTest(results=results, phase=phase):
                    win, session = self.updating_window(results)
                    self.emit(win, session, phase)
                    win.present()
                    generation = win._bank_update_generation
                    self.assertTrue(win._on_close_request(win))
                    if results:
                        self.assertIn("fingerprint library update", win._close_review_dialog.warning.get_text())
                        win._close_review_dialog.discard_button.emit("clicked")
                    self.assertTrue(session.stopped)
                    self.assertTrue(win._bank_close_pending)
                    self.assertEqual(win._bank_update_generation, generation)
                    self.assertTrue(win.get_visible())
                    self.assertTrue(win._on_close_request(win))
                    self.assertIsNone(win._close_review_dialog)
                    self.emit(win, session, "failed", message="Update stopped")
                    self.assertFalse(win.get_visible())
                    self.assertFalse(win._bank_close_pending)

    def test_accepted_check_only_close_waits_without_generation_invalidation(self):
        win = self.ready_window()
        win._cancel_bank_timer()
        with mock.patch.object(FakeBankUpdateSession, "check_only"):
            win._bank_startup_check()
        session = win._bank_update_session
        win.present()
        generation = win._bank_update_generation
        self.assertTrue(win._on_close_request(win))
        self.assertTrue(win._bank_close_pending)
        self.assertTrue(session.stopped)
        self.assertEqual(win._bank_update_generation, generation)
        self.emit(win, session, "failed", message="Check stopped")
        self.assertFalse(win.get_visible())

    def test_unaccepted_review_terminal_does_not_close_or_stop_detection(self):
        win, session = self.updating_window(results=True)
        self.assertTrue(win._on_close_request(win))
        dialog = win._close_review_dialog
        self.assertTrue(all(not button.get_sensitive() for button in dialog.copy_buttons.values()))
        with mock.patch.object(win, "_finish_close") as finish:
            self.emit(win, session, "done", installed_version=self.NEW, models=44)
        finish.assert_not_called()
        self.assertIs(win._close_review_dialog, dialog)
        self.assertFalse(win._stop_event.is_set())
        self.assertFalse(session.stopped)
        self.assertTrue(all(button.get_sensitive() for button in dialog.copy_buttons.values()))
        self.assertNotIn("update is running", dialog.warning.get_text())
        dialog.keep_button.emit("clicked")
        self.assertTrue(win._start_button.get_sensitive())

    def test_save_or_profile_failure_after_wait_leaves_usable_window(self):
        for method in ("_save_config", "_commit_current_profile"):
            with self.subTest(method=method):
                win, session = self.updating_window()
                win.present()
                win._on_close_request(win)
                with mock.patch.object(win, method, return_value=False):
                    self.emit(win, session, "failed", message="Update stopped")
                self.assertTrue(win.get_visible())
                self.assertFalse(win._bank_close_pending)
                self.assertFalse(win._bank_update_active)
                self.assertFalse(win._stop_event.is_set())
                self.assertTrue(win._start_button.get_sensitive())
                self.assertTrue(win._fetch_button.get_sensitive())

    def test_real_injected_worker_keeps_window_open_until_client_cleanup(self):
        from llm_model_tester import fingerprint
        for check_only in (False, True):
            with self.subTest(check_only=check_only):
                win = self.ready_window()
                win._cancel_bank_timer()
                entered = threading.Event()
                release = threading.Event()
                closed = threading.Event()
                worker_threads = []
                self.addCleanup(release.set)

                class Client:
                    def __init__(self):
                        worker_threads.append(threading.get_ident())

                    def close(self):
                        worker_threads.append(threading.get_ident())
                        closed.set()

                def run_check(client, *, package_dir, stopped):
                    entered.set()
                    if not release.wait(3):
                        raise RuntimeError("test did not release check")
                    return UpdateCheck(self.OLD, self.NEW, True, None)

                def run_install(client, *, project_dir, emit, stopped):
                    emit(UpdateProgress("installing", message="Checking detector startup…"))
                    entered.set()
                    if not release.wait(3):
                        raise RuntimeError("test did not release installer")
                    return InstalledBank(self.NEW, "2026-12-14T00:00:00Z", 44), None

                bank = InstalledBank(self.OLD, "2026-12-03T19:16:16.149Z", 42)
                with mock.patch.object(fingerprint, "installed_bank", return_value=bank), \
                        mock.patch.object(window, "FingerprintBankUpdateSession", side_effect=lambda emit:
                            FingerprintBankUpdateSession(emit, client_factory=Client,
                                run_check=run_check, run_install=run_install)):
                    if check_only:
                        win._bank_startup_check()
                    else:
                        win._bank_update_button.emit("clicked")
                    self.pump_until(entered.is_set, "injected worker start")
                    session = win._bank_update_session
                    win.present()
                    self.assertTrue(win._on_close_request(win))
                    self.assertTrue(win.get_visible())
                    self.assertTrue(session.running)
                    self.assertFalse(closed.is_set())
                    release.set()
                    self.pump_until(lambda: not win.get_visible(), "accepted worker close after cleanup")
                self.assertTrue(closed.is_set())
                self.assertFalse(session.running)
                self.assertEqual(len(worker_threads), 2)
                self.assertEqual(worker_threads[0], worker_threads[1])
                self.assertNotEqual(worker_threads[0], threading.get_ident())

    def test_available_and_current_update_status_and_button_visibility(self):
        win = self.ready_window()
        win._cancel_bank_timer()
        with mock.patch.object(FakeBankUpdateSession, "check_only"):
            win._bank_startup_check()
        session = win._bank_update_session
        self.emit(win, session, "available", installed_version=self.OLD, latest_version=self.NEW,
                  built_at="2026-12-03T19:16:16.149Z", models=42)
        self.assertFalse(win._bank_update_active)
        self.assertTrue(win._bank_update_button.get_visible())
        self.assertTrue(win._bank_update_button.get_sensitive())
        status = win._bank_status_label.get_text()
        self.assertNotIn(self.NEW, status)
        self.assertIn("Choose Update library to install it", status)
        win._on_bank_update(win._bank_update_button)
        self.emit(win, win._bank_update_session, "current", installed_version=self.OLD, models=42)
        self.assertIn("The installed fingerprint library is current.", win._bank_status_label.get_text())
        self.assertFalse(win._bank_update_button.get_visible())

    def test_destroy_cancels_timer_stops_worker_and_ignores_stale_events(self):
        win = self.ready_window()
        source = win._bank_check_source
        with mock.patch.object(window.GLib, "source_remove", wraps=window.GLib.source_remove) as remove:
            win.destroy()
        self.assertIn(mock.call(source), remove.call_args_list)
        self.assertEqual(win._bank_check_source, 0)
        win, session = self.updating_window()
        generation = win._bank_update_generation
        before = win._bank_status_label.get_text()
        win._handle_bank_progress(generation - 1, UpdateProgress("done", installed_version=self.NEW))
        self.assertTrue(win._bank_update_active)
        self.assertEqual(win._bank_status_label.get_text(), before)
        win.destroy()
        self.assertTrue(session.stopped)
        self.assertGreater(win._bank_update_generation, generation)
        win._handle_bank_progress(generation, UpdateProgress("done", installed_version=self.NEW))
        self.assertEqual(win._bank_status_label.get_text(), before)


if __name__ == "__main__":
    unittest.main()
