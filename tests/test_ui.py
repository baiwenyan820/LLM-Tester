from __future__ import annotations

import itertools
import unittest
from unittest import mock

try:
    import gi

    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gdk, Gtk
except (ImportError, ValueError) as exc:
    Gtk = None
    Gdk = None
    GTK_ERROR = str(exc)
else:
    GTK_ERROR = ""

if Gtk is not None and Gdk.Display.get_default() is not None:
    from llm_model_tester import window
    from llm_model_tester.profiles import LastConfig, Profile, SessionKeyStore

    GTK_AVAILABLE = True
else:
    window = None
    GTK_AVAILABLE = False
    if not GTK_ERROR:
        GTK_ERROR = "no GTK display is available"

_ids = itertools.count()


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


@unittest.skipUnless(GTK_AVAILABLE, f"GTK 4 with a display is unavailable: {GTK_ERROR}")
class WindowConfigTests(unittest.TestCase):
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

    def make_window(self, state: FakeState):
        app = Gtk.Application(
            application_id=f"com.devbulk.LlmModelTesterTest{next(_ids)}"
        )
        app.register(None)
        return app, window.MainWindow(application=app)

    def test_restart_restores_profile_test_type_fields_and_models(self) -> None:
        state = FakeState(make_profiles())
        with self.patches(state):
            _app, win = self.make_window(state)
            win._test_type.set_selected(1)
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
            self.assertEqual(win2._test_type.get_selected(), 1)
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
            win._save_config()
            self.assertEqual(
                win._connection_status.get_text(),
                "Could not save settings: disk full",
            )
            win.destroy()


if __name__ == "__main__":
    unittest.main()