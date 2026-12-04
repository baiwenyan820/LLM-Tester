from __future__ import annotations

import queue
import threading
import time
import urllib.parse
from typing import Any

import httpx

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk, Pango  # noqa: E402

from .api import fetch_models, measure_stream
from .fingerprint import (
    DetectionConfig,
    DetectionProgress,
    FingerprintSession,
    ModelDetection,
    detector_problem,
)
from .profiles import (
    LastConfig,
    Profile,
    SessionKeyStore,
    _KeyMutationQueue,
    load_config,
    load_profiles,
    make_key_store,
    new_profile,
    save_config,
    save_profiles,
    validate_base_url,
)
from .runner import ModelSummary, Progress, RunConfig, RunRecord, run_queue, summarize

DASH = "—"
AUTH_MESSAGE = (
    "Stopped: the endpoint rejected the API key or its permissions (401 or 403). "
    "Check the key and access for this endpoint in Setup, then try again."
)

COLUMNS: tuple[tuple[str, int, str], ...] = (
    ("Model", 0, ""),
    ("Success", 8, ""),
    ("TTFT (ms)", 10, "Request start to first generated text (content or reasoning)."),
    ("First byte (ms)", 12, "Request start to first response-body bytes."),
    ("Total (s)", 8, ""),
    ("Tokens/s", 8, "Reported completion tokens ÷ total request duration."),
    ("Gap p95 (ms)", 11, "95th percentile delay between consecutive generated-text events."),
)


def _format_ms(value: float | None) -> str:
    return DASH if value is None else f"{value:.1f}"


def _format_seconds(total_ms: float | None) -> str:
    return DASH if total_ms is None else f"{total_ms / 1000:.3f}"


def _format_tps(value: float | None) -> str:
    return DASH if value is None else f"{value:.1f}"


def _format_tokens(value: float | None) -> str:
    return DASH if value is None else f"{value:.0f}"


def _error_text(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


class MainWindow(Gtk.ApplicationWindow):
    def __init__(self, *, application: Gtk.Application) -> None:
        super().__init__(application=application, title="LLM Model Tester")
        self.set_default_size(1000, 760)

        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._profiles: list[Profile] = []
        self._keys: dict[str, str] = {}
        self._key_store = make_key_store()
        self._key_warning: str | None = None
        self._keys_loaded = False
        self._fetching = False
        self._queue_active = False
        self._replacement_pending = False
        self._updating_profiles = False
        self._current_profile_index = -1
        self._models_fetched = False
        self._selected_models: list[str] = []
        self._records: list[RunRecord] = []
        self._selected_model: str | None = None
        self._result_rows: dict[str, Gtk.ListBoxRow] = {}
        self._detection_results: list[ModelDetection] = []
        self._selected_detection_model: str | None = None
        self._detection_rows: dict[str, Gtk.ListBoxRow] = {}
        self._fingerprint_session: FingerprintSession | None = None
        self._model_rows: list[Gtk.ListBoxRow] = []
        self._model_checkboxes: list[Gtk.CheckButton] = []
        self._stop_event = threading.Event()
        self._key_mutations = _KeyMutationQueue(
            lambda: self._key_store,
            lambda profile_id: self._events.put(("key_saved", profile_id)),
            lambda message: self._events.put(("key_error", message)),
        )
        self._last_config = LastConfig()
        self._config_save_source = 0
        self._config_save_pending = False
        self._restoring_config = False
        self._saved_models: tuple[str, ...] | None = None
        self._restoring_models = False
        self._detection_started: float | None = None
        self._detection_activity = ""
        self._detection_target = ""

        self._build_ui()
        self._install_focus_commits()
        self._load_initial_state()
        self._update_controls()
        self.connect("close-request", self._on_close_request)
        GLib.timeout_add(100, self._drain_events)
        GLib.timeout_add(1000, self._detection_tick)

    @property
    def _current_profile(self) -> Profile | None:
        if 0 <= self._current_profile_index < len(self._profiles):
            return self._profiles[self._current_profile_index]
        return None

    def _build_ui(self) -> None:
        self._stack = Gtk.Stack()
        self._stack.set_hexpand(True)
        self._stack.set_vexpand(True)

        switcher = Gtk.StackSwitcher()
        switcher.set_stack(self._stack)

        header = Gtk.HeaderBar()
        header.set_title_widget(switcher)
        self._stop_button = Gtk.Button(label="Stop")
        self._stop_button.set_tooltip_text("Stop after the current stream chunk.")
        self._stop_button.connect("clicked", self._on_stop)
        header.pack_end(self._stop_button)
        self.set_titlebar(header)
        self.set_child(self._stack)

        self._build_setup_page()
        self._build_results_page()
        self._build_fingerprints_page()
        for entry in (self._base_entry, self._key_entry):
            entry.connect("changed", lambda *_: self._update_controls())
        self._prompt_view.get_buffer().connect("changed", lambda *_: self._update_controls())
        self._stack.set_visible_child_name("setup")

    def _section_label(self, text: str) -> Gtk.Label:
        label = Gtk.Label(label=text, xalign=0)
        label.add_css_class("title-4")
        return label

    def _caption(self, text: str) -> Gtk.Label:
        label = Gtk.Label(label=text, xalign=0)
        label.set_wrap(True)
        return label

    def _build_setup_page(self) -> None:
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_vexpand(True)
        self._setup_scroller = scroller
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        outer.append(scroller)

        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        page.set_margin_top(18)
        page.set_margin_bottom(18)
        page.set_margin_start(18)
        page.set_margin_end(18)
        scroller.set_child(page)
        type_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        type_label = Gtk.Label(label="Task", xalign=0)
        self._test_type = Gtk.DropDown(
            model=Gtk.StringList.new(["Fingerprint detection", "Speed comparison"])
        )
        type_label.set_mnemonic_widget(self._test_type)
        type_row.append(type_label)
        type_row.append(self._test_type)
        page.append(type_row)
        self._mode_hint = self._caption("")
        page.append(self._mode_hint)

        profile_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        profile_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        profile_label = Gtk.Label(label="Profile", xalign=0)
        self._profile_dropdown = Gtk.DropDown()
        self._profile_dropdown.set_hexpand(True)
        self._profile_dropdown.connect("notify::selected", self._on_profile_selected)
        profile_label.set_mnemonic_widget(self._profile_dropdown)
        self._new_button = Gtk.Button(label="New")
        self._new_button.connect("clicked", self._on_new)
        self._delete_button = Gtk.Button(label="Delete")
        self._delete_button.connect("clicked", self._on_delete)
        profile_row.append(profile_label)
        profile_row.append(self._profile_dropdown)
        profile_row.append(self._new_button)
        profile_row.append(self._delete_button)
        profile_section.append(profile_row)
        profile_section.append(self._caption(
            "Settings save automatically and are restored at startup; results last only until you close the app."
        ))
        page.append(profile_section)

        connection_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        connection_section.append(self._section_label("Connection"))
        connection_grid = Gtk.Grid(column_spacing=12, row_spacing=8)
        connection_grid.set_hexpand(True)

        name_label = Gtk.Label(label="Name", xalign=0)
        self._name_entry = Gtk.Entry()
        self._name_entry.set_hexpand(True)
        name_label.set_mnemonic_widget(self._name_entry)
        connection_grid.attach(name_label, 0, 0, 1, 1)
        connection_grid.attach(self._name_entry, 1, 0, 1, 1)

        base_label = Gtk.Label(label="Base URL", xalign=0)
        self._base_entry = Gtk.Entry()
        self._base_entry.set_hexpand(True)
        self._base_entry.set_placeholder_text("https://api.example.com/v1")
        base_label.set_mnemonic_widget(self._base_entry)
        connection_grid.attach(base_label, 0, 1, 1, 1)
        connection_grid.attach(self._base_entry, 1, 1, 1, 1)
        connection_grid.attach(
            self._caption("Enter the API root, usually ending in /v1."), 1, 2, 1, 1
        )

        key_label = Gtk.Label(label="API key", xalign=0)
        self._key_entry = Gtk.PasswordEntry()
        self._key_entry.set_hexpand(True)
        self._key_entry.set_property(
            "placeholder-text", "Optional for local servers"
        )
        key_label.set_mnemonic_widget(self._key_entry)
        connection_grid.attach(key_label, 0, 3, 1, 1)
        connection_grid.attach(self._key_entry, 1, 3, 1, 1)

        key_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._key_status = Gtk.Label(xalign=0)
        self._key_status.set_hexpand(True)
        self._key_status.set_wrap(True)
        self._forget_button = Gtk.Button(label="Forget key")
        self._forget_button.connect("clicked", self._on_forget_key)
        key_row.append(self._key_status)
        key_row.append(self._forget_button)
        connection_grid.attach(key_row, 1, 4, 1, 1)

        self._connection_status = Gtk.Label(xalign=0)
        self._connection_status.set_wrap(True)
        connection_grid.attach(self._connection_status, 1, 5, 1, 1)
        self._key_requirement = self._caption("")
        connection_grid.attach(self._key_requirement, 1, 6, 1, 1)
        connection_section.append(connection_grid)
        page.append(connection_section)

        models_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        models_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        models_heading = self._section_label("Models")
        models_heading.set_hexpand(True)
        self._fetch_button = Gtk.Button(label="Fetch models")
        self._fetch_button.connect("clicked", self._on_fetch)
        models_header.append(models_heading)
        models_header.append(self._fetch_button)
        models_section.append(models_header)

        self._models_status = Gtk.Label(xalign=0)
        self._models_status.set_wrap(True)
        models_section.append(self._models_status)

        self._search = Gtk.SearchEntry()
        self._search.set_placeholder_text("Filter models")
        self._search.update_property([Gtk.AccessibleProperty.LABEL], ["Filter models"])
        self._search.connect("search-changed", self._on_search_changed)
        models_section.append(self._search)

        models_scroll = Gtk.ScrolledWindow()
        models_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        models_scroll.set_min_content_height(160)
        models_scroll.set_has_frame(True)
        self._models_list = Gtk.ListBox()
        self._models_list.set_selection_mode(Gtk.SelectionMode.NONE)
        models_scroll.set_child(self._models_list)
        models_section.append(models_scroll)

        models_actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._select_all_button = Gtk.Button(label="Select all shown")
        self._select_all_button.connect("clicked", self._on_select_all)
        self._clear_models_button = Gtk.Button(label="Clear shown")
        self._clear_models_button.connect("clicked", self._on_clear_models)
        for button in (self._select_all_button, self._clear_models_button):
            button.set_tooltip_text("Applies only to models matching the current filter.")
        self._models_count = Gtk.Label(xalign=1)
        self._models_count.set_hexpand(True)
        self._models_count.add_css_class("dim-label")
        self._models_count.set_text("Click Fetch models to load available models.")
        models_actions.append(self._select_all_button)
        models_actions.append(self._clear_models_button)
        models_actions.append(self._models_count)
        models_section.append(models_actions)
        self._models_no_match = self._caption(
            "No models match this filter. Clear the filter to see all models."
        )
        self._models_no_match.set_visible(False)
        models_section.append(self._models_no_match)
        page.append(models_section)

        test_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        test_section.append(self._section_label("Test settings"))
        self._test_stack = Gtk.Stack()
        latency = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        prompt_label = Gtk.Label(label="Prompt", xalign=0)
        self._prompt_view = Gtk.TextView()
        self._prompt_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._prompt_view.set_accepts_tab(False)
        prompt_label.set_mnemonic_widget(self._prompt_view)
        prompt_scroll = Gtk.ScrolledWindow()
        prompt_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        prompt_scroll.set_min_content_height(96)
        prompt_scroll.set_has_frame(True)
        prompt_scroll.set_child(self._prompt_view)
        self._prompt_view.get_buffer().set_text(
            "Explain what a GPU is in 3 sentences."
        )
        latency.append(prompt_label)
        latency.append(prompt_scroll)

        runs_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        runs_label = Gtk.Label(label="Runs per model", xalign=0)
        self._runs_spin = Gtk.SpinButton.new_with_range(1, 20, 1)
        self._runs_spin.set_value(5)
        runs_row.append(runs_label)
        runs_row.append(self._runs_spin)
        latency.append(runs_row)

        self._advanced = Gtk.Expander(label="Advanced")
        self._advanced.set_expanded(False)
        advanced_grid = Gtk.Grid(column_spacing=12, row_spacing=8)
        advanced_grid.set_margin_top(8)

        max_tokens_label = Gtk.Label(label="Max tokens", xalign=0)
        self._max_tokens_spin = Gtk.SpinButton.new_with_range(1, 32768, 1)
        self._max_tokens_spin.set_value(256)
        advanced_grid.attach(max_tokens_label, 0, 0, 1, 1)
        advanced_grid.attach(self._max_tokens_spin, 1, 0, 1, 1)

        stall_label = Gtk.Label(label="Stall timeout (s)", xalign=0)
        self._stall_spin = Gtk.SpinButton.new_with_range(5, 600, 1)
        self._stall_spin.set_value(60)
        advanced_grid.attach(stall_label, 0, 1, 1, 1)
        advanced_grid.attach(self._stall_spin, 1, 1, 1, 1)

        duration_label = Gtk.Label(label="Max duration (s)", xalign=0)
        self._duration_spin = Gtk.SpinButton.new_with_range(30, 1800, 1)
        self._duration_spin.set_value(300)
        advanced_grid.attach(duration_label, 0, 2, 1, 1)
        advanced_grid.attach(self._duration_spin, 1, 2, 1, 1)

        self._usage_check = Gtk.CheckButton(label="Request token usage from server")
        self._usage_check.set_active(True)
        advanced_grid.attach(self._usage_check, 0, 3, 2, 1)
        advanced_grid.attach(
            self._caption("Needed for reported token counts and tokens/s."), 1, 4, 1, 1
        )
        self._advanced.set_child(advanced_grid)
        latency.append(self._advanced)
        self._test_stack.add_named(latency, "latency")
        fingerprints = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        detection_grid = Gtk.Grid(column_spacing=12, row_spacing=8)
        self._rounds_spin = Gtk.SpinButton.new_with_range(1, 20, 1)
        self._rounds_spin.set_value(1)
        self._detection_timeout_spin = Gtk.SpinButton.new_with_range(5, 600, 5)
        self._detection_timeout_spin.set_value(120)
        for index, (title, widget) in enumerate((
            ("Rounds", self._rounds_spin),
            ("Timeout (s)", self._detection_timeout_spin),
        )):
            label = Gtk.Label(label=title, xalign=0)
            label.set_mnemonic_widget(widget)
            detection_grid.attach(label, 0, index, 1, 1)
            detection_grid.attach(widget, 1, index, 1, 1)
        fingerprints.append(detection_grid)
        fingerprints.append(self._caption(
            "Each round sends three sequential number-generation prompts. "
            "Timeout applies to each response."
        ))
        self._test_stack.add_named(fingerprints, "fingerprints")
        test_section.append(self._test_stack)
        page.insert_child_after(test_section, connection_section)

        action_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self._start_button = Gtk.Button(label="Start test")
        self._start_button.add_css_class("suggested-action")
        self._start_button.connect("clicked", self._on_start)
        self._start_hint = self._caption("")
        action_section.append(self._start_button)
        action_section.append(self._start_hint)
        for side in ("top", "bottom", "start", "end"):
            getattr(action_section, f"set_margin_{side}")(18)
        outer.append(action_section)
        self._test_type.connect("notify::selected", self._on_test_type_selected)
        self._test_type.connect("notify::selected", lambda *_: self._schedule_config_save())
        self._usage_check.connect("toggled", lambda *_: self._schedule_config_save())
        for spin in (
            self._runs_spin,
            self._max_tokens_spin,
            self._stall_spin,
            self._duration_spin,
            self._rounds_spin,
            self._detection_timeout_spin,
        ):
            spin.connect("value-changed", lambda *_: self._schedule_config_save())
        self._prompt_view.get_buffer().connect(
            "changed", lambda *_: self._schedule_config_save()
        )

        self._stack.add_titled(outer, "setup", "Setup")

    def _build_results_page(self) -> None:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        page.set_margin_top(12)
        page.set_margin_bottom(12)
        page.set_margin_start(12)
        page.set_margin_end(12)

        page.append(
            self._caption(
                "Client-observed values; — means unavailable. Network and proxy "
                "buffering included."
            )
        )

        self._progress = Gtk.ProgressBar()
        self._progress.set_visible(False)
        self._progress.update_property([Gtk.AccessibleProperty.LABEL], ["Speed comparison progress"])
        self._run_status = self._caption("")
        self._run_status.set_focusable(True)
        page.append(self._progress)
        page.append(self._run_status)
        self._results_content_stack, self._results_setup_button = self._result_empty_state(
            page, "latency", "No speed results yet",
            "Repeat one prompt to compare how quickly models start and finish responding. "
            "This measures responsiveness, not answer quality.", "Set up speed comparison"
        )
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self._results_content_stack.add_named(content, "content")
        timings = Gtk.Expander(label="What the timings mean")
        timings.set_child(self._caption(
            "First text includes content or reasoning; first byte need not be text. "
            "Total duration includes waiting and streaming. Throughput uses server-reported "
            "completion tokens divided by total duration and is unavailable without usage. "
            "Stream-gap p95 measures gaps between text events, not tokens; the model summary "
            "is the median of the per-run p95 values."
        ))
        content.append(timings)

        header_grid = Gtk.Grid(column_spacing=8)
        header_grid.set_margin_start(6)
        header_grid.set_margin_end(6)
        header_grid.set_margin_bottom(4)
        for column, (title, width, tooltip) in enumerate(COLUMNS):
            label = Gtk.Label(label=title, xalign=0 if column == 0 else 1)
            if width:
                label.set_width_chars(width)
            if column == 0:
                label.set_hexpand(True)
                label.set_width_chars(18)
            if tooltip:
                label.set_tooltip_text(tooltip)
            header_grid.attach(label, column, 0, 1, 1)

        self._results_list = Gtk.ListBox()
        self._results_list.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self._results_list.connect("row-selected", self._on_result_selected)
        results_scroll = Gtk.ScrolledWindow()
        results_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        results_scroll.set_vexpand(True)
        results_scroll.set_child(self._results_list)

        self._detail_view = Gtk.TextView()
        self._detail_view.set_editable(False)
        self._detail_view.set_cursor_visible(False)
        self._detail_view.set_monospace(True)
        self._detail_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._detail_view.set_top_margin(8)
        self._detail_view.set_bottom_margin(8)
        self._detail_view.set_left_margin(8)
        self._detail_view.set_right_margin(8)
        self._detail_buffer = self._detail_view.get_buffer()
        self._detail_view.update_property([Gtk.AccessibleProperty.LABEL], ["Speed comparison details"])
        detail_scroll = Gtk.ScrolledWindow()
        detail_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        detail_scroll.set_vexpand(True)
        detail_scroll.set_has_frame(True)
        detail_scroll.set_child(self._detail_view)


        self._speed_interpretation = self._caption("")
        self._result_panes(content, header_grid, results_scroll, detail_scroll, self._speed_interpretation)
        self._results_content_stack.set_visible_child_name("empty")
        self._stack.add_titled(page, "results", "Speed results")

    def _on_test_type_selected(self, _dropdown: Gtk.DropDown, _pspec: Any) -> None:
        detection = self._test_type_value() == "fingerprints"
        self._test_stack.set_visible_child_name("fingerprints" if detection else "latency")
        self._stop_button.set_tooltip_text(
            "Stop the detector and keep completed models." if detection
            else "Stop after the current stream chunk."
        )
        self._start_button.set_label("Start fingerprint detection" if detection else "Start speed comparison")
        self._mode_hint.set_text(
            "Compares number sequences from each selected model with a fixed reference bank. "
            "It suggests candidates, not a verified identity." if detection else
            "Repeats one prompt to measure how quickly responses start and stream. "
            "It does not judge answer quality."
        )
        self._key_requirement.set_text(
            "Required for fingerprint detection. Use the key supplied with this endpoint." if detection else
            "Optional for speed comparison if this endpoint accepts requests without a key."
        )
        self._key_entry.set_property("placeholder-text",
            "Required for fingerprint detection" if detection else "Optional for local servers")
        self._update_controls()

    def _build_fingerprints_page(self) -> None:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        page.set_margin_top(12)
        page.set_margin_bottom(12)
        page.set_margin_start(12)
        page.set_margin_end(12)
        page.append(self._caption(
            "Rankings are relative to the detector's reference bank, not proof of "
            "the upstream model's identity. Confidence requires three valid "
            "samples and a calibrated ranking."
        ))
        self._fp_progress = Gtk.ProgressBar()
        self._fp_progress.set_visible(False)
        self._fp_progress.update_property([Gtk.AccessibleProperty.LABEL], ["Fingerprint detection progress"])
        self._fp_status = self._caption("")
        self._fp_status.set_focusable(True)
        page.append(self._fp_progress)
        page.append(self._fp_status)
        self._fp_content_stack, self._fp_setup_button = self._result_empty_state(
            page, "fingerprints", "No fingerprint results yet",
            "Compare number sequences with a fixed reference bank to investigate which model "
            "an endpoint might serve. The result is evidence, not proof of identity.",
            "Set up fingerprint detection"
        )
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self._fp_content_stack.add_named(content, "content")
        header = Gtk.Grid(column_spacing=8)
        header.set_margin_start(6)
        header.set_margin_end(6)
        for column, (title, width) in enumerate((
            ("Model", 0), ("Rounds", 8), ("Latest candidate", 24), ("Confidence", 18)
        )):
            label = Gtk.Label(label=title, xalign=0 if column == 0 else 1)
            label.set_width_chars(width)
            label.set_hexpand(column == 0)
            if column == 0:
                label.set_width_chars(18)
            tooltips = ("Endpoint model being tested.", "Scored rounds / requested rounds.",
                        "First candidate in the latest scored round.",
                        "Calibrated probability within the reference bank, not proof of identity.")
            label.set_tooltip_text(tooltips[column])
            header.attach(label, column, 0, 1, 1)
        self._fp_list = Gtk.ListBox()
        self._fp_list.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self._fp_list.connect("row-selected", self._on_detection_selected)
        results_scroll = Gtk.ScrolledWindow()
        results_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        results_scroll.set_vexpand(True)
        results_scroll.set_child(self._fp_list)
        detail = Gtk.TextView()
        detail.set_editable(False)
        detail.set_cursor_visible(False)
        detail.set_monospace(True)
        detail.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        detail.set_top_margin(8)
        detail.set_bottom_margin(8)
        detail.set_left_margin(8)
        detail.set_right_margin(8)
        self._fp_detail_buffer = detail.get_buffer()
        detail.update_property([Gtk.AccessibleProperty.LABEL], ["Fingerprint detection details"])
        detail_scroll = Gtk.ScrolledWindow()
        detail_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        detail_scroll.set_vexpand(True)
        detail_scroll.set_has_frame(True)
        detail_scroll.set_child(detail)
        self._fp_interpretation = self._caption("")
        self._result_panes(content, header, results_scroll, detail_scroll, self._fp_interpretation)
        self._fp_content_stack.set_visible_child_name("empty")
        self._stack.add_titled(page, "fingerprints", "Fingerprint results")

    def _result_empty_state(
        self, page: Gtk.Box, mode: str, title: str, body: str, action: str
    ) -> tuple[Gtk.Stack, Gtk.Button]:
        stack = Gtk.Stack(vexpand=True, hexpand=True)
        empty = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        empty.set_valign(Gtk.Align.CENTER)
        empty.set_halign(Gtk.Align.CENTER)
        empty.append(Gtk.Image.new_from_icon_name("system-search-symbolic"))
        empty.append(self._section_label(title))
        explanation = self._caption(body)
        explanation.set_max_width_chars(62)
        empty.append(explanation)
        button = Gtk.Button(label=action)
        button.set_halign(Gtk.Align.CENTER)
        button.connect("clicked", lambda *_: self._setup_workflow(mode))
        empty.append(button)
        stack.add_named(empty, "empty")
        page.append(stack)
        return stack, button

    def _result_panes(
        self, content: Gtk.Box, header: Gtk.Grid, results_scroll: Gtk.ScrolledWindow,
        detail_scroll: Gtk.ScrolledWindow, interpretation: Gtk.Label
    ) -> None:
        adjustment = Gtk.Adjustment()
        header_scroll = Gtk.ScrolledWindow(hadjustment=adjustment)
        header_scroll.set_policy(Gtk.PolicyType.EXTERNAL, Gtk.PolicyType.NEVER)
        header_scroll.set_child(header)
        results_scroll.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        results_scroll.set_hadjustment(adjustment)
        upper = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        upper.append(header_scroll)
        upper.append(results_scroll)
        lower = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        interpretation.set_focusable(True)
        lower.append(interpretation)
        lower.append(detail_scroll)
        paned = Gtk.Paned(orientation=Gtk.Orientation.VERTICAL, vexpand=True)
        paned.set_position(250)
        paned.set_shrink_start_child(True)
        paned.set_shrink_end_child(True)
        paned.set_resize_start_child(True)
        paned.set_resize_end_child(True)
        paned.set_start_child(upper)
        paned.set_end_child(lower)
        content.append(paned)

    def _setup_workflow(self, mode: str) -> None:
        if self._queue_active or self._replacement_pending:
            return
        self._test_type.set_selected(0 if mode == "fingerprints" else 1)
        self._stack.set_visible_child_name("setup")
        self._setup_scroller.get_vadjustment().set_value(0)
        self._focus_requirement()

    def _announce_status(self, message: str) -> None:
        if hasattr(self, "announce"):
            self.announce(message, Gtk.AccessibleAnnouncementPriority.MEDIUM)

    def _rebuild_fingerprints(self) -> None:
        previous = self._selected_detection_model
        child = self._fp_list.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            self._fp_list.remove(child)
            child = next_child
        self._detection_rows = {}
        for result in self._detection_results:
            row = Gtk.ListBoxRow()
            row.model_name = result.model
            grid = Gtk.Grid(column_spacing=8)
            grid.set_margin_start(6)
            grid.set_margin_end(6)
            latest = result.latest_scored_round
            values = (
                result.model,
                f"{result.scored_rounds}/{result.requested_rounds}",
                latest.candidates[0].display_name if latest else DASH,
                result.confidence_status,
            )
            for column, (value, width) in enumerate(zip(values, (0, 8, 24, 18))):
                label = Gtk.Label(label=value, xalign=0 if column == 0 else 1)
                if width:
                    label.set_width_chars(width)
                if column in (0, 2):
                    label.set_ellipsize(Pango.EllipsizeMode.END)
                    label.set_max_width_chars(width or 18)
                    if column == 0:
                        label.set_width_chars(18)
                    label.set_tooltip_text(value)
                label.set_hexpand(column == 0)
                grid.attach(label, column, 0, 1, 1)
            row.set_child(grid)
            self._detection_rows[result.model] = row
            self._fp_list.append(row)
        active = self._queue_active and self._test_type_value() == "fingerprints"
        self._fp_content_stack.set_visible_child_name("content" if self._detection_rows or active else "empty")
        if not self._detection_rows:
            self._selected_detection_model = None
            self._fp_detail_buffer.set_text("")
            self._fp_interpretation.set_text("")
            return
        target = self._detection_rows.get(previous) if previous else None
        self._fp_list.select_row(target or next(iter(self._detection_rows.values())))

    def _on_detection_selected(
        self, _list_box: Gtk.ListBox, row: Gtk.ListBoxRow | None
    ) -> None:
        if row is None:
            self._fp_interpretation.set_text("")
            return
        self._selected_detection_model = row.model_name
        result = next(item for item in self._detection_results if item.model == row.model_name)
        self._fp_interpretation.set_text(self._detection_interpretation(result))
        lines = [
            f"Model: {result.model}",
            f"Reference bank: {result.bank_models if result.bank_models is not None else DASH} "
            "models. Ranking is relative; it is not proof of the upstream model's identity.",
        ]
        if result.error:
            lines.append(f"Error: {result.error}")
        if result.cancelled:
            lines.append("Detection was cancelled; completed rounds are retained.")
        for round_result in result.rounds:
            lines.extend((
                "",
                f"Round {round_result.index}: {round_result.label} "
                f"({round_result.used_outputs}/{round_result.sample_count} valid samples)",
                round_result.reason,
            ))
            for rank, candidate in enumerate(round_result.candidates, 1):
                value = (f"{candidate.probability:.1%}"
                         if round_result.label == "Calibrated ranking" and candidate.probability is not None
                         else f"score {candidate.score:.3f}")
                lines.append(
                    f"{rank}. {candidate.display_name} ({candidate.family_name}) — {value}"
                )
            if round_result.error:
                lines.append(f"Error: {round_result.error}")
            for index, error in round_result.sample_errors:
                lines.append(f"Sample {index}: {error}")
        if not result.rounds:
            lines.append("No rounds were returned.")
        self._fp_detail_buffer.set_text("\n".join(lines))

    def _detection_interpretation(self, result: ModelDetection) -> str:
        latest = result.latest_scored_round
        if latest is None:
            message = "No round produced a candidate ranking. Review the errors below before trying again."
        else:
            candidate = latest.candidates[0].display_name
            status = result.confidence_status
            if latest.label == "Calibrated ranking" and latest.candidates[0].probability is not None:
                message = (
                    f"{candidate} ranked first in the latest scored round, with {status} calibrated "
                    "probability within the reference bank. This is not a probability that the "
                    "endpoint's identity is verified."
                )
            elif status == "Partial":
                message = (
                    f"{candidate} ranked first, but only {latest.used_outputs} of {latest.sample_count} "
                    "samples were valid in that round. This is partial evidence; calibrated confidence "
                    "is unavailable. Review sample errors before deciding whether to rerun."
                )
            elif status == "Not a model reply":
                message = (
                    "The detector flagged the latest scored replies as not looking like normal "
                    "language-model replies. Do not treat its candidate ranking as identity evidence."
                )
            else:
                message = (
                    f"{candidate} ranked first, but this ranking has no calibrated confidence. "
                    "Treat it as a lead relative to the reference bank, not proof of identity."
                )
            if result.rounds[-1] is not latest:
                message += (" A later round did not produce a ranking; the candidate above comes "
                            f"from round {latest.index}.")
        if result.cancelled:
            message += " Detection was stopped; completed evidence is retained."
        if result.error or any(item.error or item.sample_errors for item in result.rounds):
            message += (
                " Some detection work failed. Review the errors below and check the connection, "
                "key and timeout before retrying."
            )
        return message

    def _set_detection_status(self) -> None:
        if self._detection_started is None:
            return
        elapsed = int(time.monotonic() - self._detection_started)
        parts = (self._detection_target, f"{elapsed}s", self._detection_activity)
        self._fp_status.set_text(" · ".join(part for part in parts if part))

    def _detection_tick(self) -> bool:
        if self._fingerprint_session is not None:
            self._set_detection_status()
            self._fp_progress.pulse()
        return GLib.SOURCE_CONTINUE

    def _handle_detection_progress(self, progress: DetectionProgress) -> None:
        self._fp_progress.set_fraction(
            progress.completed / progress.total if progress.total else 0.0
        )
        if progress.kind == "model_started":
            self._detection_target = progress.model or ""
            self._detection_activity = f"detecting {progress.rounds} round(s)"
            self._set_detection_status()
        elif progress.kind == "model_progress":
            self._detection_activity = progress.message
            self._set_detection_status()
        elif progress.kind == "model_finished":
            result = progress.result
            if result is not None:
                self._detection_results.append(result)
                self._rebuild_fingerprints()
                detail = (result.error or ("Stopped." if result.cancelled else
                          f"{result.scored_rounds}/{result.requested_rounds} rounds scored."))
                self._detection_target = result.model
                self._detection_activity = detail
                self._fp_status.set_text(f"{result.model}: {detail}")
        elif progress.kind == "queue_done":
            self._queue_active = False
            self._fingerprint_session = None
            self._update_controls()
            if progress.reason == "auth":
                message = AUTH_MESSAGE
            elif progress.reason == "stopped":
                message = "Stopped. Completed evidence is retained below."
            elif progress.reason == "error":
                message = f"Detection failed: {progress.message}. Check the connection, key and timeout; completed evidence is retained below."
            else:
                message = f"Finished: {progress.completed} models."
            self._fp_status.set_text(message)
            self._detection_started = None
            self._detection_activity = ""
            self._fp_progress.set_visible(False)
            self._rebuild_fingerprints()
            self._announce_status(message)

    def _install_focus_commits(self) -> None:
        for widget in (self._name_entry, self._base_entry, self._key_entry):
            controller = Gtk.EventControllerFocus()
            controller.connect("leave", self._on_field_leave)
            widget.add_controller(controller)

    def _on_field_leave(self, _controller: Gtk.EventControllerFocus) -> None:
        self._commit_current_profile()

    def _test_type_value(self) -> str:
        return "fingerprints" if self._test_type.get_selected() == 0 else "latency"

    def _current_config(self) -> LastConfig:
        buffer = self._prompt_view.get_buffer()
        profile = self._current_profile
        return LastConfig(
            profile_id=profile.id if profile is not None else "",
            prompt=buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True),
            runs=self._runs_spin.get_value_as_int(),
            max_tokens=self._max_tokens_spin.get_value_as_int(),
            stall_timeout_s=self._stall_spin.get_value_as_int(),
            max_duration_s=self._duration_spin.get_value_as_int(),
            request_usage=self._usage_check.get_active(),
            test_type=self._test_type_value(),
            rounds=self._rounds_spin.get_value_as_int(),
            detection_timeout_s=self._detection_timeout_spin.get_value_as_int(),
            selected_models=(
                self._saved_models
                if self._saved_models is not None
                else tuple(self._checked_models())
            ),
        )

    def _save_config(self) -> bool:
        if self._config_save_source:
            GLib.source_remove(self._config_save_source)
        self._config_save_source = 0
        self._config_save_pending = False
        self._last_config = self._current_config()
        try:
            save_config(self._last_config)
        except OSError as exc:
            self._connection_status.set_text(f"Could not save settings: {exc}")
            return False
        return True

    def _schedule_config_save(self) -> None:
        if self._restoring_config or self._config_save_pending:
            return
        self._config_save_pending = True
        self._config_save_source = GLib.timeout_add(500, self._save_config_deferred)

    def _save_config_deferred(self) -> bool:
        self._config_save_source = 0
        self._save_config()
        return GLib.SOURCE_REMOVE

    def _load_initial_state(self) -> None:
        config = load_config()
        self._last_config = config
        self._saved_models = config.selected_models
        self._restoring_config = True
        messages: list[str] = []
        try:
            profiles, warning = load_profiles()
        except OSError as exc:
            profiles = []
            warning = None
            messages.append(f"Could not load profiles: {exc}")

        if not profiles:
            profiles = [new_profile()]
            try:
                save_profiles(profiles)
            except OSError as exc:
                messages.append(f"Could not save profile: {exc}")
        if warning:
            messages.append(warning)

        self._profiles = profiles
        selected = next(
            (profile for profile in profiles if profile.id == config.profile_id), None
        )
        if selected is None:
            selected = profiles[0]
            if config.profile_id:
                messages.append(
                    "Last configuration restored; the saved profile no longer exists."
                )
            restored = ""
        else:
            restored = "Last configuration restored."
        self._current_profile_index = self._repopulate_profiles(selected.id)
        self._load_profile_fields(selected)
        self._test_type.set_selected(0 if config.test_type == "fingerprints" else 1)
        self._on_test_type_selected(self._test_type, None)
        buffer = self._prompt_view.get_buffer()
        buffer.set_text(config.prompt)
        self._runs_spin.set_value(config.runs)
        self._max_tokens_spin.set_value(config.max_tokens)
        self._stall_spin.set_value(config.stall_timeout_s)
        self._duration_spin.set_value(config.max_duration_s)
        self._usage_check.set_active(config.request_usage)
        self._rounds_spin.set_value(config.rounds)
        self._detection_timeout_spin.set_value(config.detection_timeout_s)
        if messages:
            self._connection_status.set_text("\n".join(messages))
        elif restored:
            self._connection_status.set_text(restored)

        self._restoring_config = False
        threading.Thread(target=self._load_keys_worker, daemon=True).start()

    def _repopulate_profiles(self, select_id: str | None) -> int:
        names = [profile.name for profile in self._profiles]
        index = 0
        if select_id is not None:
            for position, profile in enumerate(self._profiles):
                if profile.id == select_id:
                    index = position
                    break
        self._updating_profiles = True
        try:
            self._profile_dropdown.set_model(Gtk.StringList.new(names))
            if names:
                self._profile_dropdown.set_selected(index)
        finally:
            self._updating_profiles = False
        return index

    def _load_profile_fields(self, profile: Profile | None) -> None:
        if profile is None:
            self._name_entry.set_text("")
            self._base_entry.set_text("")
        else:
            self._name_entry.set_text(profile.name)
            self._base_entry.set_text(profile.base_url)
        self._key_entry.set_text("")
        self._connection_status.set_text("")
        self._show_key_status()
        self._update_controls()

    def _show_key_status(self) -> None:
        if self._key_warning:
            self._key_status.set_text(
                "Keyring unavailable; keys are kept for this session only."
            )
            return
        profile = self._current_profile
        if profile is not None and self._keys.get(profile.id):
            self._key_status.set_text("Key stored securely.")
        else:
            self._key_status.set_text("No stored key.")

    def _sync_dropdown_name(self) -> None:
        profile = self._current_profile
        model = self._profile_dropdown.get_model()
        if profile is None or model is None:
            return
        index = self._current_profile_index
        if 0 <= index < model.get_n_items():
            self._updating_profiles = True
            try:
                model.splice(index, 1, [profile.name])
            finally:
                self._updating_profiles = False

    def _on_profile_selected(self, _dropdown: Gtk.DropDown, _pspec: Any) -> None:
        if self._updating_profiles:
            return
        index = self._profile_dropdown.get_selected()
        if index == Gtk.INVALID_LIST_POSITION or index == self._current_profile_index:
            return
        if self._current_profile is not None and not self._commit_current_profile():
            self._updating_profiles = True
            try:
                self._profile_dropdown.set_selected(self._current_profile_index)
            finally:
                self._updating_profiles = False
            return
        self._current_profile_index = index
        self._load_profile_fields(self._profiles[index])
        self._schedule_config_save()

    def _commit_current_profile(self) -> bool:
        profile = self._current_profile
        if profile is None:
            return True

        name = self._name_entry.get_text().strip()
        if not name:
            name = (
                urllib.parse.urlparse(self._base_entry.get_text()).hostname
                or "Untitled profile"
            )
            self._name_entry.set_text(name)
        profile.name = name
        profile.base_url = self._base_entry.get_text().strip()
        self._sync_dropdown_name()

        try:
            save_profiles(self._profiles)
        except OSError as exc:
            self._connection_status.set_text(f"Could not save profile: {exc}")
            return False
        self._connection_status.set_text("")

        key = self._key_entry.get_text().strip()
        if key:
            profile_id = profile.id
            label = f"LLM Model Tester: {profile.name}"
            self._keys[profile_id] = key
            self._key_entry.set_text("")
            self._key_mutations.set(profile_id, label, key)
        self._update_controls()
        return True

    def _load_keys_worker(self) -> None:
        loaded: dict[str, str] = {}
        warning: str | None = None
        for profile in list(self._profiles):
            try:
                secret = self._key_store.get(profile.id)
            except Exception as exc:
                warning = _error_text(exc)
                session_store = SessionKeyStore()
                for cached_id, cached_secret in loaded.items():
                    session_store.set(cached_id, "", cached_secret)
                self._key_store = session_store
                break
            if secret:
                loaded[profile.id] = secret
        self._events.put(("keys_loaded", (loaded, warning)))

    def _effective_key(self) -> str:
        typed = self._key_entry.get_text().strip()
        if typed:
            return typed
        profile = self._current_profile
        if profile is None:
            return ""
        return self._keys.get(profile.id, "")

    def _on_new(self, _button: Gtk.Button) -> None:
        if not self._commit_current_profile():
            return
        profile = new_profile()
        candidate = [*self._profiles, profile]
        try:
            save_profiles(candidate)
        except OSError as exc:
            self._connection_status.set_text(f"Could not save profile: {exc}")
            return
        self._profiles = candidate
        self._current_profile_index = self._repopulate_profiles(profile.id)
        self._load_profile_fields(profile)
        self._schedule_config_save()
        self._base_entry.grab_focus()

    def _on_delete(self, _button: Gtk.Button) -> None:
        if self._queue_active or not self._commit_current_profile():
            return
        profile = self._current_profile
        if profile is None:
            return
        dialog = Gtk.AlertDialog()
        dialog.set_message(f'Delete profile "{profile.name}"?')
        dialog.set_buttons(["Cancel", "Delete"])
        dialog.set_cancel_button(0)
        dialog.set_default_button(0)
        dialog.choose(self, None, self._on_delete_choice)

    def _on_delete_choice(self, dialog: Gtk.AlertDialog, result: Any) -> None:
        try:
            choice = dialog.choose_finish(result)
        except GLib.Error:
            return
        if choice != 1:
            return
        profile = self._current_profile
        if profile is None:
            return
        index = self._current_profile_index
        candidate = [item for item in self._profiles if item.id != profile.id]
        try:
            save_profiles(candidate)
        except OSError as exc:
            self._connection_status.set_text(f"Could not save profile: {exc}")
            return
        self._profiles = candidate
        self._keys.pop(profile.id, None)
        self._key_mutations.clear(profile.id)

        fallback_error = ""
        if not self._profiles:
            fallback = new_profile()
            try:
                save_profiles([fallback])
            except OSError as exc:
                fallback_error = f"Could not save profile: {exc}"
            self._profiles = [fallback]
        next_index = min(index, len(self._profiles) - 1)
        self._current_profile_index = self._repopulate_profiles(
            self._profiles[next_index].id
        )
        self._load_profile_fields(self._current_profile)
        self._schedule_config_save()
        if fallback_error:
            self._connection_status.set_text(fallback_error)

    def _on_forget_key(self, _button: Gtk.Button) -> None:
        profile = self._current_profile
        if profile is None:
            return
        self._keys.pop(profile.id, None)
        self._key_entry.set_text("")
        self._key_mutations.clear(profile.id)
        self._show_key_status()
        self._update_controls()

    def _on_fetch(self, _button: Gtk.Button) -> None:
        if self._queue_active or self._replacement_pending or self._fetching:
            return
        if not self._commit_current_profile():
            return
        base_url = self._base_entry.get_text().strip()
        error = validate_base_url(base_url)
        if error:
            self._connection_status.set_text(error)
            self._base_entry.grab_focus()
            return
        if self._fetching or self._queue_active:
            return
        self._fetching = True
        self._fetch_button.set_label("Fetching…")
        self._models_status.set_text("")
        self._update_controls()
        threading.Thread(
            target=self._fetch_worker,
            args=(base_url.rstrip("/"), self._effective_key()),
            daemon=True,
        ).start()

    def _fetch_worker(self, base_url: str, api_key: str) -> None:
        try:
            with httpx.Client(trust_env=True, follow_redirects=False) as client:
                models = fetch_models(client, base_url, api_key)
        except Exception as exc:
            self._events.put(("models_error", _error_text(exc)))
        else:
            self._events.put(("models_ok", models))

    def _rebuild_models(self, models: list[str]) -> None:
        child = self._models_list.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            self._models_list.remove(child)
            child = next_child
        self._model_rows = []
        self._model_checkboxes = []
        wanted = set(self._saved_models or ())
        self._restoring_models = True
        try:
            for model in models:
                row = Gtk.ListBoxRow()
                row.model_name = model
                checkbox = Gtk.CheckButton(label=model)
                checkbox.set_halign(Gtk.Align.FILL)
                checkbox.set_hexpand(True)
                model_label = checkbox.get_first_child()
                while model_label is not None and not isinstance(model_label, Gtk.Label):
                    model_label = model_label.get_next_sibling()
                if isinstance(model_label, Gtk.Label):
                    model_label.set_ellipsize(Pango.EllipsizeMode.END)
                    model_label.set_max_width_chars(60)
                checkbox.set_tooltip_text(model)
                checkbox.connect("toggled", self._on_model_toggled)
                checkbox.set_active(model in wanted)
                row.set_child(checkbox)
                self._models_list.append(row)
                self._model_rows.append(row)
                self._model_checkboxes.append(checkbox)
        finally:
            self._restoring_models = False
        self._models_fetched = True
        self._search.set_text("")
        self._apply_model_filter()
        matched = any(box.get_active() for box in self._model_checkboxes)
        if len(models) == 1 and not matched:
            self._model_checkboxes[0].set_active(True)
        self._update_model_count()
        self._update_controls()
        if not models:
            return
        self._saved_models = None
        self._schedule_config_save()

    def _on_search_changed(self, _entry: Gtk.SearchEntry) -> None:
        self._apply_model_filter()

    def _apply_model_filter(self) -> None:
        term = self._search.get_text().casefold().strip()
        for row in self._model_rows:
            row.set_visible(term in row.model_name.casefold())
        self._models_no_match.set_visible(bool(term) and not any(row.get_visible() for row in self._model_rows))

    def _on_model_toggled(self, _checkbox: Gtk.CheckButton) -> None:
        self._update_model_count()
        self._update_controls()
        if not self._restoring_models:
            self._schedule_config_save()

    def _update_model_count(self) -> None:
        if not self._models_fetched:
            self._models_count.set_text("Click Fetch models to load available models.")
            return
        selected = sum(1 for box in self._model_checkboxes if box.get_active())
        self._models_count.set_text(f"{selected} selected")

    def _visible_checkboxes(self) -> list[Gtk.CheckButton]:
        return [
            box
            for row, box in zip(self._model_rows, self._model_checkboxes)
            if row.get_visible()
        ]

    def _on_select_all(self, _button: Gtk.Button) -> None:
        for box in self._visible_checkboxes():
            box.set_active(True)
        self._update_model_count()

    def _on_clear_models(self, _button: Gtk.Button) -> None:
        for box in self._visible_checkboxes():
            box.set_active(False)
        self._update_model_count()

    def _checked_models(self) -> list[str]:
        return [
            box.get_label()
            for box in self._model_checkboxes
            if box.get_active()
        ]

    def _start_requirement(self) -> str | None:
        if not self._keys_loaded:
            return "Checking saved API keys…"
        if self._fetching:
            return "Fetching models…"
        if self._queue_active:
            return "A test is running. Stop it or wait for it to finish."
        error = validate_base_url(self._base_entry.get_text())
        if error:
            return error
        if not self._checked_models():
            return "Select at least one model."
        if self._test_type_value() == "fingerprints":
            if not self._effective_key():
                return "Fingerprint detection requires an API key. Enter the key supplied with this endpoint."
            return detector_problem()
        buffer = self._prompt_view.get_buffer()
        if not buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True).strip():
            return "Enter a prompt."
        return None

    def _focus_requirement(self) -> None:
        requirement = self._start_requirement()
        if validate_base_url(self._base_entry.get_text()):
            target = self._base_entry
            self._connection_status.set_text(requirement or "")
        elif self._test_type_value() == "fingerprints" and not self._effective_key():
            target = self._key_entry
            self._key_requirement.set_text(
                "Fingerprint detection requires an API key. Enter the key supplied with this endpoint."
            )
        elif not self._checked_models():
            target = self._models_list
            self._models_status.set_text(requirement or "")
        elif requirement and self._test_type_value() == "latency":
            target = self._prompt_view
        else:
            target = self._start_button
        target.grab_focus()

    def _on_start(self, _button: Gtk.Button) -> None:
        if self._queue_active or self._replacement_pending:
            return
        if not self._commit_current_profile():
            return
        if self._start_requirement():
            self._update_controls()
            self._focus_requirement()
            return
        if not self._save_config():
            return
        detection = self._test_type_value() == "fingerprints"
        if self._detection_results if detection else self._records:
            workflow = "fingerprint" if detection else "speed"
            task = "fingerprint detection" if detection else "speed comparison"
            dialog = Gtk.AlertDialog()
            dialog.set_message(f"Replace the {workflow} results from this session?")
            dialog.set_detail(f"Starting another {task} clears these results. They cannot be recovered.")
            dialog.set_buttons(["Cancel", "Replace"])
            dialog.set_cancel_button(0)
            dialog.set_default_button(0)
            self._replacement_pending = True
            self._update_controls()
            dialog.choose(self, None, self._on_replace_results_choice)
        else:
            self._begin_selected_test()

    def _on_replace_results_choice(self, dialog: Gtk.AlertDialog, result: Any) -> None:
        pending = self._replacement_pending
        self._replacement_pending = False
        try:
            choice = dialog.choose_finish(result)
        except GLib.Error:
            choice = 0
        self._update_controls()
        if pending and choice == 1:
            self._begin_selected_test()
        else:
            self._start_button.grab_focus()

    def _begin_selected_test(self) -> None:
        if self._queue_active or self._replacement_pending or not self._commit_current_profile():
            return
        if self._start_requirement():
            self._update_controls()
            self._focus_requirement()
            return
        if not self._save_config():
            return
        base_url = self._base_entry.get_text().strip()
        models = self._checked_models()
        if self._test_type_value() == "fingerprints":
            self._start_detection(base_url.rstrip("/"), models)
            return
        buffer = self._prompt_view.get_buffer()
        prompt = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True).strip()

        config = RunConfig(
            prompt=prompt,
            max_tokens=self._max_tokens_spin.get_value_as_int(),
            runs=self._runs_spin.get_value_as_int(),
            stall_timeout_s=float(self._stall_spin.get_value()),
            max_duration_s=float(self._duration_spin.get_value()),
            request_usage=self._usage_check.get_active(),
        )
        api_key = self._effective_key()
        self._selected_models = list(models)
        self._records = []
        self._selected_model = None
        self._stop_event.clear()
        self._queue_active = True
        self._progress.set_fraction(0.0)
        self._progress.set_visible(True)
        self._run_status.set_text("Starting speed comparison…")
        self._stack.set_visible_child_name("results")
        self._rebuild_results()
        self._update_controls()
        self._run_status.grab_focus()
        self._announce_status("Starting speed comparison…")
        threading.Thread(
            target=self._run_worker,
            args=(list(models), base_url.rstrip("/"), api_key, config),
            daemon=True,
        ).start()

    def _start_detection(self, base_url: str, models: list[str]) -> None:
        api_key = self._effective_key()
        if self._start_requirement():
            self._update_controls()
            self._focus_requirement()
            return
        self._detection_results = []
        self._selected_detection_model = None
        self._fp_detail_buffer.set_text("")
        self._fp_progress.set_fraction(0.0)
        self._fp_progress.set_visible(True)
        self._detection_started = time.monotonic()
        self._detection_activity = "starting"
        self._detection_target = ""
        self._set_detection_status()
        self._queue_active = True
        self._stack.set_visible_child_name("fingerprints")
        self._rebuild_fingerprints()
        config = DetectionConfig(
            rounds=self._rounds_spin.get_value_as_int(),
            timeout_s=self._detection_timeout_spin.get_value_as_int(),
        )
        self._fingerprint_session = FingerprintSession(
            models, base_url, api_key, config,
            lambda progress: self._events.put(("detection_progress", progress)),
        )
        self._update_controls()
        self._fp_status.grab_focus()
        self._announce_status("Starting fingerprint detection…")
        self._fingerprint_session.start()

    def _run_worker(
        self,
        models: list[str],
        base_url: str,
        api_key: str,
        config: RunConfig,
    ) -> None:
        try:
            with httpx.Client(trust_env=True, follow_redirects=False) as client:
                run_queue(
                    client,
                    models,
                    base_url=base_url,
                    api_key=api_key,
                    config=config,
                    emit=lambda progress: self._events.put(("progress", progress)),
                    stop=self._stop_event,
                    measure=measure_stream,
                )
        except Exception as exc:
            self._events.put(("queue_error", _error_text(exc)))
        finally:
            self._events.put(("queue_exit", None))

    def _on_stop(self, _button: Gtk.Button) -> None:
        if self._fingerprint_session is not None:
            self._fingerprint_session.stop()
            self._detection_activity = "stopping"
            self._set_detection_status()
        else:
            self._stop_event.set()
            self._run_status.set_text("Stopping after the current chunk…")
        self._stop_button.set_sensitive(False)

    def _make_result_row(self, summary: ModelSummary) -> Gtk.ListBoxRow:
        row = Gtk.ListBoxRow()
        row.model_name = summary.model
        row.summary = summary
        grid = Gtk.Grid(column_spacing=8)
        grid.set_margin_start(6)
        grid.set_margin_end(6)
        values = (
            summary.model,
            f"{summary.ok}/{summary.attempted}",
            _format_ms(summary.ttft_ms),
            _format_ms(summary.first_byte_ms),
            _format_seconds(summary.total_ms),
            _format_tps(summary.tps),
            _format_ms(summary.gap_p95_ms),
        )
        for column, value in enumerate(values):
            label = Gtk.Label(label=value, xalign=0 if column == 0 else 1)
            width = COLUMNS[column][1]
            if width:
                label.set_width_chars(width)
            if column == 0:
                label.set_hexpand(True)
                label.set_ellipsize(Pango.EllipsizeMode.END)
                label.set_width_chars(18)
                label.set_max_width_chars(18)
                label.set_tooltip_text(summary.model)
            grid.attach(label, column, 0, 1, 1)
        row.set_child(grid)
        return row

    def _rebuild_results(self) -> None:
        previous = self._selected_model
        child = self._results_list.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            self._results_list.remove(child)
            child = next_child
        self._result_rows = {}
        for summary in summarize(self._records, self._selected_models):
            row = self._make_result_row(summary)
            self._result_rows[summary.model] = row
            self._results_list.append(row)
        active = self._queue_active and self._test_type_value() == "latency"
        self._results_content_stack.set_visible_child_name("content" if self._result_rows or active else "empty")
        if not self._result_rows:
            self._selected_model = None
            self._detail_buffer.set_text("")
            self._speed_interpretation.set_text("")
            return
        target = self._result_rows.get(previous) if previous is not None else None
        if target is None:
            target = next(iter(self._result_rows.values()))
        self._results_list.select_row(target)

    def _on_result_selected(
        self, _list_box: Gtk.ListBox, row: Gtk.ListBoxRow | None
    ) -> None:
        if row is None:
            self._speed_interpretation.set_text("")
            return
        self._selected_model = row.model_name
        self._render_detail(row.model_name)

    def _render_detail(self, model: str) -> None:
        row = self._result_rows.get(model)
        summary = row.summary if row is not None else None
        lines: list[str] = []
        if summary is not None:
            if not summary.attempted:
                interpretation = f"{model}: no runs have finished yet."
            elif not summary.ok:
                interpretation = (f"{model}: none of {summary.attempted} attempted runs succeeded. "
                                  "Review the errors below before comparing timings.")
            else:
                interpretation = (
                    f"{model}: {summary.ok} of {summary.attempted} attempted runs succeeded. "
                    f"Median time to first text: {_format_ms(summary.ttft_ms)} ms; median total "
                    f"duration: {_format_seconds(summary.total_ms)} s. Speed does not measure answer quality."
                )
            self._speed_interpretation.set_text(interpretation)
            lines.append(
                f"Model: {model} — {summary.ok}/{summary.attempted} ok | "
                f"First byte {_format_ms(summary.first_byte_ms)} ms | "
                f"TTFT {_format_ms(summary.ttft_ms)} ms | "
                f"Total {_format_seconds(summary.total_ms)} s | "
                f"Tokens/s {_format_tps(summary.tps)} | "
                f"Gap p95 {_format_ms(summary.gap_p95_ms)} ms | "
                f"Tokens {_format_tokens(summary.tokens)}"
            )
        for record in [item for item in self._records if item.model == model]:
            result = record.result
            lines.append("")
            lines.append(
                f"Run {record.run_index}: {result.status} "
                f"(HTTP {result.http_status if result.http_status is not None else DASH})"
            )
            lines.append(
                f"first byte {_format_ms(result.first_byte_ms)} ms | "
                f"TTFT {_format_ms(result.ttft_ms)} ms | "
                f"total {_format_seconds(result.total_ms)} s"
            )
            lines.append(
                f"tokens {_format_tokens(result.tokens)} | "
                f"tok/s {_format_tps(result.tps)} | "
                f"decode tok/s {_format_tps(result.decode_tps)}"
            )
            lines.append(
                f"gaps p50 {_format_ms(result.gap_p50_ms)} ms, "
                f"p95 {_format_ms(result.gap_p95_ms)} ms, "
                f"max {_format_ms(result.gap_max_ms)} ms"
            )
            lines.append(
                f"finish_reason="
                f"{result.finish_reason if result.finish_reason is not None else DASH}"
            )
            if result.reasoning:
                lines.append(f"reasoning: {result.reasoning}")
            if result.content:
                lines.append(f"response: {result.content}")
            if result.error:
                lines.append(f"error: {result.error}")
        self._detail_buffer.set_text("\n".join(lines))

    def _handle_keys_loaded(
        self, payload: tuple[dict[str, str], str | None]
    ) -> None:
        loaded, warning = payload
        profile_ids = {profile.id for profile in self._profiles}
        loaded = {key: value for key, value in loaded.items() if key in profile_ids}
        self._keys = {**loaded, **self._keys}
        self._keys_loaded = True
        if warning:
            self._key_warning = warning
            self._key_status.set_tooltip_text(warning)
        self._show_key_status()
        self._update_controls()

    def _handle_key_error(self, message: str) -> None:
        session_store = SessionKeyStore()
        for profile_id, secret in self._keys.items():
            session_store.set(profile_id, "", secret)
        self._key_store = session_store
        self._key_warning = message
        self._key_status.set_tooltip_text(message)
        self._show_key_status()
        self._update_controls()

    def _handle_models_ok(self, models: list[str]) -> None:
        self._fetching = False
        self._fetch_button.set_label("Fetch models")
        if models:
            self._models_status.set_text(f"{len(models)} models found.")
        else:
            self._models_status.set_text("No models returned.")
        self._rebuild_models(models)

    def _handle_models_error(self, message: str) -> None:
        self._fetching = False
        self._fetch_button.set_label("Fetch models")
        self._models_status.set_text(message)
        self._update_controls()

    def _handle_progress(self, progress: Progress) -> None:
        if progress.kind == "run_started":
            self._run_status.set_text(
                f"{progress.model} · run {progress.run_index} · {progress.completed} of {progress.total} "
                "runs finished. Waiting for the response…"
            )
            return
        if progress.kind == "run_finished":
            if progress.record is not None:
                self._records.append(progress.record)
            self._rebuild_results()
            if progress.total:
                self._progress.set_fraction(progress.completed / progress.total)
            result = progress.record.result if progress.record is not None else None
            if result is None:
                detail = "done"
            elif result.status == "ok":
                detail = "ok"
            else:
                detail = result.error or result.status
            self._run_status.set_text(
                f"{progress.model}, run {progress.run_index}: {detail}"
            )
            return
        if progress.kind == "queue_done":
            self._queue_active = False
            self._update_controls()
            if progress.total:
                self._progress.set_fraction(progress.completed / progress.total)
            if progress.reason == "auth":
                message = AUTH_MESSAGE
            elif progress.reason == "stopped":
                message = "Stopped. Completed runs and partial responses are kept below."
            else:
                ok_count = sum(record.result.status == "ok" for record in self._records)
                message = (f"Finished: {ok_count} of {len(self._records)} runs succeeded. "
                           "Select a model to review its results.")
            self._run_status.set_text(message)
            self._progress.set_visible(False)
            self._rebuild_results()
            self._announce_status(message)

    def _handle_queue_error(self, message: str) -> None:
        self._queue_active = False
        self._update_controls()
        message = (f"Speed comparison failed: {message}. Check the connection and try again; "
                   "any completed results are kept below.")
        self._run_status.set_text(message)
        self._progress.set_visible(False)
        self._rebuild_results()
        self._announce_status(message)

    def _drain_events(self) -> bool:
        while True:
            try:
                kind, payload = self._events.get_nowait()
            except queue.Empty:
                break
            if kind == "keys_loaded":
                self._handle_keys_loaded(payload)
            elif kind == "key_saved":
                if self._current_profile is not None and payload == self._current_profile.id:
                    self._show_key_status()
                    self._update_controls()
            elif kind == "key_error":
                self._handle_key_error(payload)
            elif kind == "models_ok":
                self._handle_models_ok(payload)
            elif kind == "models_error":
                self._handle_models_error(payload)
            elif kind == "progress":
                self._handle_progress(payload)
            elif kind == "detection_progress":
                self._handle_detection_progress(payload)
            elif kind == "queue_error":
                self._handle_queue_error(payload)
            elif kind == "queue_exit":
                self._queue_active = False
                self._update_controls()
        return GLib.SOURCE_CONTINUE

    def _on_close_request(self, _window: Gtk.Window) -> bool:
        self._replacement_pending = False
        if not self._commit_current_profile():
            self._update_controls()
            return True
        self._save_config()
        self._stop_event.set()
        if self._fingerprint_session is not None:
            self._fingerprint_session.stop()
        return False

    def _update_controls(self) -> None:
        busy = self._queue_active or self._replacement_pending
        for widget in (
            self._profile_dropdown,
            self._new_button,
            self._delete_button,
            self._name_entry,
            self._base_entry,
            self._key_entry,
            self._search,
            self._select_all_button,
            self._clear_models_button,
            self._prompt_view,
            self._runs_spin,
            self._max_tokens_spin,
            self._stall_spin,
            self._duration_spin,
            self._usage_check,
            self._test_type,
            self._rounds_spin,
            self._detection_timeout_spin,
        ):
            widget.set_sensitive(not busy)
        for checkbox in self._model_checkboxes:
            checkbox.set_sensitive(not busy)
        self._fetch_button.set_sensitive(
            self._keys_loaded and not self._fetching and not busy
        )
        requirement = self._start_requirement()
        self._start_button.set_sensitive(requirement is None and not self._replacement_pending)
        self._start_hint.set_text(requirement or "")
        self._start_button.update_property([Gtk.AccessibleProperty.DESCRIPTION], [requirement or ""])
        self._forget_button.set_sensitive(not busy and bool(self._effective_key()))
        self._results_setup_button.set_sensitive(not busy)
        self._fp_setup_button.set_sensitive(not busy)
        stopping = (self._fingerprint_session.stopping if self._fingerprint_session
                    else self._stop_event.is_set())
        self._stop_button.set_sensitive(self._queue_active and not stopping)
