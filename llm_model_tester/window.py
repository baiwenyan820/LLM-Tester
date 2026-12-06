from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
import urllib.parse
from dataclasses import dataclass, replace
from itertools import islice
from typing import Any

import httpx

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gio, GLib, GObject, Gtk, Pango  # noqa: E402

from .api import CHAT_COMPLETIONS, RESPONSES, DiscoveredModel, fetch_models, measure_stream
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

from .reasoning import (
    POSITIVE_EFFORTS, PROMPTS, PROMPT_SUITE, ReasoningAttempt, ReasoningConfig,
    ReasoningEligibility, ReasoningOverride, ReasoningProgress, ReasoningSummary, ReasoningTarget, ReasoningVariant,
    classify_reasoning_acceptance, classify_reasoning_result, endpoint_scope, lookup_reasoning_override,
    matching_reasoning_preset, reasoning_preset_controls, reasoning_presets, reasoning_variants,
    resolve_reasoning_target, run_reasoning_queue, summarize_reasoning, validate_reasoning_controls,
)

TEST_OPTIONS = (("fingerprints", "Fingerprint detection"), ("latency", "Speed comparison"),
                ("reasoning", "Reasoning controls"))
DASH = "—"
COMPACT_TABS_CSS = ".compact-tabs button { padding-left: 4px; padding-right: 4px; }"
AUTH_MESSAGE = (
    "Stopped: the endpoint rejected the API key or its permissions (401 or 403). "
    "Check the key and access for this endpoint in Setup, then try again."
)

COLUMNS: tuple[tuple[str, int, str], ...] = (
    ("Model", 0, ""),
    ("Runs", 20, "Successful/planned runs. Attempted, failed, and unrun counts are in the selected model detail."),
    ("Time to first text (ms)", 22, "Request start to first generated text (content or reasoning)."),
    ("Total duration (s)", 18, "Includes waiting and streaming."),
    ("Tokens/s", 8, "Reported completion tokens ÷ total request duration."),
)
FINGERPRINT_COLUMN_WIDTHS = (16, 11, 20, 22, 12)
REASONING_MODEL_WIDTHS = (22, 20, 20, 13)
REASONING_VARIANT_WIDTHS = (22, 20, 20, 9)
REASONING_VARIANT_MAX_HEIGHT = 220
COMPACT_RESULT_HEIGHT = 640

PROTOCOL_OPTIONS: tuple[tuple[str, str], ...] = (
    (CHAT_COMPLETIONS, "Chat Completions"),
    (RESPONSES, "Responses"),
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


def _count_text(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _human_run_status(status: str) -> str:
    return {"ok": "Succeeded", "error": "Failed", "cancelled": "Cancelled"}.get(status, "Failed")


def _format_setting_value(value: str | int | float | bool) -> str:
    return "Enabled" if value is True else "Disabled" if value is False else str(value)


def _reasoning_direction_cell(acceptance: str, finding: str) -> str:
    return f"Acceptance: {acceptance}\nFinding: {finding}"


_VARIANT_SETTING = re.compile(r"^(?P<model>.+) variant (?P<index>\d+) (?P<side>off|on) JSON$")


def _extract_variant_plans(settings: tuple[tuple[str, str | int | float | bool], ...]) -> dict[str, tuple[dict[str, str], ...]]:
    plans: dict[str, dict[int, dict[str, str]]] = {}
    for name, value in settings:
        match = _VARIANT_SETTING.match(name)
        if match:
            plans.setdefault(match["model"], {}).setdefault(int(match["index"]), {})[match["side"]] = str(value)
    return {model: tuple(plans[model][index] for index in sorted(plans[model])) for model in plans}


def _selected_scope_text(models: list[str]) -> str:
    if not models:
        return "No models selected."
    suffix = f" +{len(models) - 2}" if len(models) > 2 else ""
    return "Selected: " + ", ".join(models[:2]) + suffix


def _full_scope_text(models: list[str]) -> str:
    return "Selected: " + ", ".join(models) if models else "No models selected."


def _safe_endpoint(url: str) -> str:
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return "Invalid endpoint"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))


def _reasoning_eligibility_text(reason: str) -> str:
    return {"Catalog: reasoning can be off": "Catalog: reasoning can be off",
            "Catalog: reasoning-only model": "Catalog: reasoning-only model",
            "Catalog: partial off support": "Catalog: partial off support",
            "Unknown support - exploratory check": "Unknown support — exploratory check",
            "Saved reasoning override": "Saved reasoning override",
            "Invalid reasoning controls": "Invalid saved reasoning controls",
            "Duplicate reasoning overrides": "Duplicate saved reasoning controls"}.get(reason, reason)


def _reasoning_finding_text(status: str, mode: str) -> str:
    return {"Off observed": "All three completed off requests reported zero reasoning tokens.",
            "Reasoning observed despite off": "The endpoint reported reasoning evidence with the off control.",
            "Reasoning observed": "The endpoint reported reasoning evidence with the on control.",
            "Enabled reasoning not observed": "All three completed on requests reported zero reasoning tokens. Adaptive reasoning or provider reporting may explain this.",
            "Request rejected": f"An {mode} request was rejected; another request field may be responsible.",
            "Inconclusive": f"{mode.capitalize()} evidence is missing or incomplete; no conclusion is available."}[status]


@dataclass(frozen=True)
class ResultSnapshot:
    profile_name: str
    endpoint: str
    models: tuple[str, ...]
    settings: tuple[tuple[str, str | int | float | bool], ...]
    started_at: str = ""


def _contrast(first: tuple[float, float, float], second: tuple[float, float, float]) -> float:
    def luminance(color: tuple[float, float, float]) -> float:
        linear = tuple(value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in color)
        return sum(value * weight for value, weight in zip(linear, (0.2126, 0.7152, 0.0722)))
    light, dark = sorted((luminance(first), luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def _selection_foreground(background: tuple[float, float, float], foreground: tuple[float, float, float], candidates: tuple[tuple[float, float, float], ...]) -> tuple[float, float, float] | None:
    if _contrast(background, foreground) >= 4.5:
        return None
    best = max(candidates, key=lambda color: _contrast(background, color), default=None)
    return best if best is not None and _contrast(background, best) >= 4.5 else None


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
        self._fetch_generation: int = 0
        self._queue_active = False
        self._queue_generation = 0
        self._replacement_pending = False
        self._replacement_dialog: Gtk.Window | None = None
        self._updating_profiles = False
        self._loading_profile_fields = False
        self._current_profile_index = -1
        self._models_fetched = False
        self._models_fetched_count = 0
        self._fetch_focus_hint = False
        self._model_filter_term = ""
        self._first_model_mapped = False
        self._models_adjust_handler = 0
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
        self._restored_note = ""
        self._saved_models: tuple[str, ...] | None = None
        self._restoring_models = False
        self._detection_started: float | None = None
        self._detection_total = 0
        self._detection_completed = 0
        self._detection_activity = ""
        self._detection_target = ""
        self._snapshots: dict[str, ResultSnapshot | None] = {mode: None for mode, _ in TEST_OPTIONS}
        self._report_keys: dict[str, str] = {}
        self._model_discovery: dict[str, DiscoveredModel] = {}
        self._models_scope: tuple[str, str, str] | None = None
        self._reasoning_overrides: tuple[ReasoningOverride, ...] = ()
        self._reasoning_attempts: list[ReasoningAttempt] = []
        self._reasoning_eligibility: tuple[tuple[str, ReasoningEligibility], ...] = ()
        self._reasoning_variants: dict[str, tuple[ReasoningVariant, ...]] = {}
        self._reasoning_rows: dict[tuple[str, int], Gtk.ListBoxRow] = {}
        self._reasoning_summaries: dict[tuple[str, int], ReasoningSummary] = {}
        self._reasoning_model_rows: dict[str, Gtk.ListBoxRow] = {}
        self._selected_reasoning_model: str | None = None
        self._selected_reasoning_variant: tuple[str, int] | None = None
        self._reasoning_key = ""
        self._capability_dialog: Gtk.Window | None = None
        self._provenance: dict[str, tuple[Gtk.Label, Gtk.Expander, Gtk.Label]] = {}
        self._result_actions: dict[str, tuple[Gtk.Button, ...]] = {}
        self._result_action_actions: dict[str, Gio.SimpleAction] = {}
        self._result_panes_by_mode: dict[str, Gtk.Paned] = {}
        self._waiting_queues: dict[str, Gtk.ListBox] = {}
        self._waiting_rows: dict[str, dict[str, Gtk.ListBoxRow]] = {}
        self._waiting_states: dict[str, dict[str, str]] = {}
        self._waiting_scrolls: dict[str, Gtk.ScrolledWindow] = {}
        self._waiting_boxes: dict[str, Gtk.Box] = {}
        self._waiting_copy: dict[str, tuple[Gtk.Label, Gtk.Label]] = {}
        self._queue_disclosures: dict[str, Gtk.Expander] = {}
        self._result_contents: dict[str, Gtk.Box] = {}
        self._speed_runs = 0
        self._copy_feedback: dict[str, Gtk.Label] = {}
        self._copy_feedback_sources: dict[str, int] = {}
        self._install_result_actions()
        self._build_ui()

        self._install_focus_commits()
        self._install_selection_contrast()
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
        self._stack.set_vhomogeneous(False)
        self._stack.set_hhomogeneous(False)

        switcher = Gtk.StackSwitcher()
        switcher.set_stack(self._stack)
        switcher.add_css_class("compact-tabs")

        header = Gtk.HeaderBar()
        header.set_title_widget(switcher)
        self._stop_button = Gtk.Button(label="Stop")
        self._stop_button.set_tooltip_text("Stop after the current stream chunk.")
        self._stop_button.connect("clicked", self._on_stop)
        header.pack_end(self._stop_button)
        self.set_titlebar(header)
        self.set_child(self._stack)

        self._build_setup_page()
        self._build_fingerprints_page()
        self._build_results_page()
        self._build_reasoning_page()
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

    def _reading_label(self, description: str) -> Gtk.Label:
        label = Gtk.Label(xalign=0)
        label.set_wrap(True)
        label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        label.set_selectable(True)
        label.set_focusable(True)
        label.add_css_class("monospace")
        for side in ("top", "bottom", "start", "end"):
            getattr(label, f"set_margin_{side}")(8)
        label.update_property([Gtk.AccessibleProperty.DESCRIPTION], [description])
        return label

    def _protocol_value(self) -> str:
        index = self._protocol_dropdown.get_selected()
        if 0 <= index < len(PROTOCOL_OPTIONS):
            return PROTOCOL_OPTIONS[index][0]
        return CHAT_COMPLETIONS

    def _protocol_label(self) -> str:
        return PROTOCOL_OPTIONS[self._protocol_index(self._protocol_value())][1]

    @staticmethod
    def _protocol_index(protocol: str) -> int:
        for index, (value, _label) in enumerate(PROTOCOL_OPTIONS):
            if value == protocol:
                return index
        return 0

    def _sync_usage_availability(self) -> None:
        if self._protocol_value() == RESPONSES:
            self._usage_check.set_sensitive(False)
            self._usage_caption.set_text("Responses always reports token usage.")
        else:
            self._usage_check.set_sensitive(True)
            self._usage_caption.set_text("Needed for reported token counts and tokens/s.")

    def _on_protocol_selected(self, _dropdown: Gtk.DropDown, _pspec: Any) -> None:
        self._sync_usage_availability()
        if self._loading_profile_fields:
            return
        self._expand_connection()
        self._refresh_connection_summary()
        self._commit_current_profile()

    def _build_setup_page(self) -> None:
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_vexpand(True)
        self._setup_scroller = scroller
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        outer.append(scroller)

        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        page.set_margin_top(12)
        page.set_margin_bottom(12)
        page.set_margin_start(12)
        page.set_margin_end(12)
        scroller.set_child(page)
        scroller.get_child().set_scroll_to_focus(True)
        type_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        type_label = Gtk.Label(label="Task", xalign=0)
        self._test_type = Gtk.DropDown(
            model=Gtk.StringList.new([label for _, label in TEST_OPTIONS])
        )
        type_label.set_mnemonic_widget(self._test_type)
        type_label.set_text_with_mnemonic("_Task")
        type_row.append(type_label)
        type_row.append(self._test_type)
        profile_label = Gtk.Label(label="Profile", xalign=0)
        self._profile_dropdown = Gtk.DropDown()
        self._profile_dropdown.set_hexpand(True)
        self._profile_dropdown.connect("notify::selected", self._on_profile_selected)
        profile_label.set_mnemonic_widget(self._profile_dropdown)
        profile_label.set_text_with_mnemonic("_Profile")
        self._new_button = Gtk.Button(label="New")
        self._new_button.connect("clicked", self._on_new)
        self._delete_button = Gtk.Button(label="Delete")
        self._delete_button.connect("clicked", self._on_delete)
        type_row.append(profile_label)
        type_row.append(self._profile_dropdown)
        type_row.append(self._new_button)
        type_row.append(self._delete_button)
        page.append(type_row)
        self._mode_hint = self._caption("")
        page.append(self._mode_hint)
        self._profile_caption = self._caption("")
        self._refresh_profile_caption()

        connection_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        connection_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        connection_header.set_hexpand(True)
        connection_header.append(self._section_label("Connection"))
        self._connection_summary = Gtk.Label(xalign=0, hexpand=True)
        self._connection_summary.set_ellipsize(Pango.EllipsizeMode.END)
        self._connection_summary.set_width_chars(1)
        connection_header.append(self._connection_summary)
        connection_grid = Gtk.Grid(column_spacing=12, row_spacing=6)
        connection_grid.set_hexpand(True)

        name_label = Gtk.Label(label="Name", xalign=0)
        self._name_entry = Gtk.Entry()
        self._name_entry.set_hexpand(True)
        name_label.set_mnemonic_widget(self._name_entry)
        name_label.set_text_with_mnemonic("_Name")
        connection_grid.attach(name_label, 0, 0, 1, 1)
        connection_grid.attach(self._name_entry, 1, 0, 1, 1)

        base_label = Gtk.Label(label="Base URL", xalign=0)
        self._base_entry = Gtk.Entry()
        self._base_entry.set_hexpand(True)
        self._base_entry.set_placeholder_text("https://api.example.com/v1")
        base_label.set_mnemonic_widget(self._base_entry)
        base_label.set_text_with_mnemonic("_Base URL")
        connection_grid.attach(base_label, 0, 1, 1, 1)
        connection_grid.attach(self._base_entry, 1, 1, 1, 1)

        self._base_url_hint = self._caption("Enter the API root, usually ending in /v1.")
        connection_grid.attach(self._base_url_hint, 1, 2, 1, 1)

        protocol_label = Gtk.Label(label="Protocol", xalign=0)
        self._protocol_dropdown = Gtk.DropDown(
            model=Gtk.StringList.new([label for _value, label in PROTOCOL_OPTIONS])
        )
        self._protocol_dropdown.set_selected(0)
        self._protocol_dropdown.set_hexpand(True)
        protocol_label.set_mnemonic_widget(self._protocol_dropdown)
        protocol_label.set_text_with_mnemonic("Proto_col")
        connection_grid.attach(protocol_label, 0, 3, 1, 1)
        connection_grid.attach(self._protocol_dropdown, 1, 3, 1, 1)

        self._protocol_help = self._caption(
            "Most endpoints use Chat Completions; choose Responses only when the endpoint requires it."
        )
        connection_grid.attach(self._protocol_help, 1, 4, 1, 1)

        key_label = Gtk.Label(label="API key", xalign=0)
        self._key_entry = Gtk.PasswordEntry()
        self._key_entry.set_hexpand(True)
        self._key_entry.set_property(
            "placeholder-text", "Optional for local servers"
        )
        key_label.set_mnemonic_widget(self._key_entry)
        key_label.set_text_with_mnemonic("API _key")
        connection_grid.attach(key_label, 0, 5, 1, 1)
        connection_grid.attach(self._key_entry, 1, 5, 1, 1)

        key_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._key_status = Gtk.Label(xalign=0)
        self._key_status.set_hexpand(True)
        self._key_status.set_wrap(True)
        self._forget_button = Gtk.Button(label="Forget key")
        self._forget_button.connect("clicked", self._on_forget_key)
        key_row.append(self._key_status)
        key_row.append(self._forget_button)
        connection_grid.attach(key_row, 1, 6, 1, 1)

        self._connection_status = Gtk.Label(xalign=0)
        self._connection_status.set_wrap(True)
        self._connection_status.set_visible(False)
        self._connection_expander = Gtk.Expander()
        self._connection_expander.set_label_widget(connection_header)
        self._connection_expander.update_property([Gtk.AccessibleProperty.LABEL], ["Connection"])
        connection_form = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        connection_form.append(connection_grid)
        connection_form.append(self._profile_caption)
        self._connection_expander.set_child(connection_form)
        self._connection_expander.connect("notify::expanded", self._on_connection_expanded)
        connection_section.append(self._connection_expander)
        connection_section.append(self._connection_status)
        for entry in (self._name_entry, self._base_entry, self._key_entry):
            entry.connect("changed", self._on_connection_field_changed)
        page.append(connection_section)

        models_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        models_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        models_heading = self._section_label("Models")
        models_heading.set_hexpand(True)
        self._fetch_button = Gtk.Button(label="Fetch models")
        self._fetch_button.connect("clicked", self._on_fetch)
        self._cancel_fetch_button = Gtk.Button(label="Cancel fetch")
        self._cancel_fetch_button.set_visible(False)
        self._cancel_fetch_button.connect("clicked", self._cancel_fetch)
        models_header.append(models_heading)
        models_header.append(self._fetch_button)
        models_header.append(self._cancel_fetch_button)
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
        self._models_scroll = models_scroll
        models_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        models_scroll.set_min_content_height(96)
        models_scroll.set_max_content_height(200)
        models_scroll.set_propagate_natural_height(True)
        models_scroll.set_has_frame(True)
        self._models_list = Gtk.ListBox()
        self._models_list.set_selection_mode(Gtk.SelectionMode.NONE)
        self._models_placeholder = Gtk.ListBoxRow()
        self._models_placeholder.set_selectable(False)
        self._models_placeholder.set_activatable(False)
        placeholder_label = self._caption("No models loaded yet. Fetch models to begin.")
        for side in ("top", "bottom", "start", "end"):
            getattr(placeholder_label, f"set_margin_{side}")(8)
        self._models_placeholder.set_child(placeholder_label)
        self._models_list.append(self._models_placeholder)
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
        models_actions.append(self._select_all_button)
        models_actions.append(self._clear_models_button)
        models_actions.append(self._models_count)
        models_section.append(models_actions)
        self._models_section = models_section

        test_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        test_section.append(self._section_label("Test settings"))
        self._test_stack = Gtk.Stack()
        self._test_stack.set_vhomogeneous(False)
        latency = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        prompt_label = Gtk.Label(label="Prompt", xalign=0)
        self._prompt_view = Gtk.TextView()
        self._prompt_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._prompt_view.set_accepts_tab(False)
        prompt_label.set_mnemonic_widget(self._prompt_view)
        prompt_label.set_text_with_mnemonic("Pr_ompt")
        prompt_scroll = Gtk.ScrolledWindow()
        prompt_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        prompt_scroll.set_min_content_height(64)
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
        runs_label.set_text_with_mnemonic("_Runs per model")
        runs_label.set_mnemonic_widget(self._runs_spin)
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
        max_tokens_label.set_text_with_mnemonic("Ma_x tokens")
        max_tokens_label.set_mnemonic_widget(self._max_tokens_spin)
        advanced_grid.attach(max_tokens_label, 0, 0, 1, 1)
        advanced_grid.attach(self._max_tokens_spin, 1, 0, 1, 1)

        stall_label = Gtk.Label(label="Stall timeout (s)", xalign=0)
        self._stall_spin = Gtk.SpinButton.new_with_range(5, 600, 1)
        self._stall_spin.set_value(60)
        stall_label.set_text_with_mnemonic("St_all timeout (s)")
        stall_label.set_mnemonic_widget(self._stall_spin)
        advanced_grid.attach(stall_label, 0, 1, 1, 1)
        advanced_grid.attach(self._stall_spin, 1, 1, 1, 1)

        duration_label = Gtk.Label(label="Max duration (s)", xalign=0)
        self._duration_spin = Gtk.SpinButton.new_with_range(30, 1800, 1)
        self._duration_spin.set_value(300)
        duration_label.set_text_with_mnemonic("Max _duration (s)")
        duration_label.set_mnemonic_widget(self._duration_spin)
        advanced_grid.attach(duration_label, 0, 2, 1, 1)
        advanced_grid.attach(self._duration_spin, 1, 2, 1, 1)

        self._usage_check = Gtk.CheckButton(label="Request token usage from server")
        self._usage_check.set_active(True)
        advanced_grid.attach(self._usage_check, 0, 3, 2, 1)
        self._usage_caption = self._caption(
            "Needed for reported token counts and tokens/s."
        )
        advanced_grid.attach(self._usage_caption, 1, 4, 1, 1)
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
            ("Round_s requested", self._rounds_spin),
            ("Timeo_ut (s)", self._detection_timeout_spin),
        )):
            label = Gtk.Label(label=title, xalign=0)
            label.set_mnemonic_widget(widget)
            label.set_text_with_mnemonic(title)
            detection_grid.attach(label, 0, index, 1, 1)
            detection_grid.attach(widget, 1, index, 1, 1)
        fingerprints.append(detection_grid)
        fingerprints.append(self._caption(
            "Each round sends three sequential number-generation prompts. "
            "Timeout applies to each response."
        ))
        self._test_stack.add_named(fingerprints, "fingerprints")
        reasoning = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        limits = Gtk.Grid(column_spacing=12, row_spacing=8)
        self._reasoning_max_tokens_spin = Gtk.SpinButton.new_with_range(1, 32768, 1)
        self._reasoning_max_tokens_spin.set_value(4096)
        self._reasoning_timeout_spin = Gtk.SpinButton.new_with_range(5, 600, 1)
        self._reasoning_timeout_spin.set_value(120)
        for index, (title, widget) in enumerate((
            ("Ma_x output tokens", self._reasoning_max_tokens_spin),
            ("Response timeo_ut (s)", self._reasoning_timeout_spin),
        )):
            label = Gtk.Label(label=title, xalign=0)
            label.set_mnemonic_widget(widget)
            label.set_text_with_mnemonic(title)
            limits.attach(label, 0, index, 1, 1)
            limits.attach(widget, 1, index, 1, 1)
            widget.connect("value-changed", lambda *_: self._schedule_config_save())
        reasoning.append(limits)
        self._reasoning_sweep_check = Gtk.CheckButton(label="Try multiple disabling parameters")
        self._reasoning_sweep_check.set_active(True)
        self._reasoning_sweep_check.connect("toggled", lambda *_: (self._schedule_config_save(), self._update_controls()))
        reasoning.append(self._reasoning_sweep_check)
        reasoning.append(self._caption("The configured control runs first, then a bounded sweep of exploratory controls. Uncheck to test one control. The estimate counts requests; duration depends on endpoint response times."))
        reasoning.append(self._caption(
            "Three fixed prompts, each with off and on, for every control variant. "
            "Accepted requests may still ignore the control. Token usage is always requested; "
            "missing telemetry is inconclusive."
        ))
        self._reasoning_prompts = Gtk.Expander(label="Prompts")
        self._reasoning_prompts.set_child(self._caption("\n\n".join(PROMPTS)))
        reasoning.append(self._reasoning_prompts)
        self._test_stack.add_named(reasoning, "reasoning")
        test_section.append(self._test_stack)
        page.append(models_section)
        page.append(test_section)

        action_section = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        # Keep Start and its scope visible even when the setup list needs to scroll.
        self._start_button = Gtk.Button(label="Start test")
        self._start_button.add_css_class("suggested-action")
        self._start_button.set_valign(Gtk.Align.CENTER)
        self._start_button.connect("clicked", self._on_start)
        self._start_hint = self._caption("")
        self._start_hint.set_wrap(True)
        self._start_hint.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._start_hint.set_hexpand(True)
        action_section.append(self._start_button)
        action_section.append(self._start_hint)
        for side in ("top", "bottom", "start", "end"):
            getattr(action_section, f"set_margin_{side}")(10)
        outer.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))
        outer.append(action_section)
        self._test_type.connect("notify::selected", self._on_test_type_selected)
        self._test_type.connect("notify::selected", lambda *_: self._schedule_config_save())
        self._usage_check.connect("toggled", lambda *_: self._schedule_config_save())
        self._protocol_dropdown.connect("notify::selected", self._on_protocol_selected)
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

    def _discovery_scope(self) -> tuple[str, str, str]:
        profile = self._current_profile
        return (profile.id if profile else "", endpoint_scope(self._base_entry.get_text()), self._protocol_value())

    def _editable_reasoning(self, models: list[str]) -> tuple[tuple[str, ReasoningEligibility], ...]:
        if self._models_scope != self._discovery_scope():
            return tuple((model, ReasoningEligibility("invalid", "Fetch models for this endpoint and protocol before checking reasoning"))
                         for model in models)
        profile_id, scope, protocol = self._discovery_scope()
        values = []
        for model in models:
            saved = lookup_reasoning_override(self._reasoning_overrides, profile_id=profile_id,
                endpoint_scope=scope, protocol=protocol, model=model)
            eligibility = saved if isinstance(saved, ReasoningEligibility) else resolve_reasoning_target(
                self._model_discovery.get(model, DiscoveredModel(model)), saved, protocol=protocol)
            values.append((model, eligibility))
        return tuple(values)

    def _update_reasoning_models(self) -> None:
        reasoning = self._test_type_value() == "reasoning"
        values = dict(self._editable_reasoning([row.model_name for row in self._model_rows])) if reasoning else {}
        ready = self._models_scope == self._discovery_scope()
        busy = self._queue_active or self._fetching or self._replacement_pending
        for row, checkbox in zip(self._model_rows, self._model_checkboxes):
            row.reasoning_annotation.set_visible(reasoning)
            row.capability_button.set_visible(reasoning)
            row.capability_button.set_sensitive(ready and not busy)
            if reasoning:
                reason = _reasoning_eligibility_text(values[row.model_name].reason)
                row.reasoning_annotation.set_text(reason)
                row.update_property([Gtk.AccessibleProperty.LABEL], [f"{row.model_name}: {reason}"])
                row.capability_button.set_label("Fix controls…" if values[row.model_name].target is None else "Controls…")
                checkbox.update_property([Gtk.AccessibleProperty.DESCRIPTION], [reason])
                row.capability_button.update_property([Gtk.AccessibleProperty.LABEL], [f"{row.capability_button.get_label()} for {row.model_name}"])
            else:
                row.update_property([Gtk.AccessibleProperty.LABEL], [row.model_name])
                checkbox.update_property([Gtk.AccessibleProperty.DESCRIPTION], [row.model_name])
        dialog = self._capability_dialog
        if dialog is not None:
            dialog.editors.set_sensitive(not busy and dialog.scope == self._discovery_scope() and ready)
            dialog.save_button.set_sensitive(not busy and dialog.scope == self._discovery_scope() and ready and dialog.controls_valid)
            dialog.remove_button.set_sensitive(not busy and dialog.scope == self._discovery_scope() and ready and any(
                (item.profile_id, item.endpoint_scope, item.protocol, item.model) == (*dialog.scope, dialog.model_id)
                for item in self._reasoning_overrides))

    def _open_capability(self, model: str) -> None:
        if self._queue_active or self._fetching or self._replacement_pending or self._models_scope != self._discovery_scope():
            return
        if self._capability_dialog is not None:
            self._capability_dialog.present()
            return
        key = self._effective_key()
        dialog = Gtk.Window(title=f"Reasoning controls: {model.replace(key, '[redacted]') if key else model}")
        dialog.add_css_class(self._window_css_class)
        dialog.set_transient_for(self)
        dialog.set_modal(True)
        dialog.set_default_size(620, -1)
        dialog.scope = self._discovery_scope()
        dialog.model_id = model
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for side in ("top", "bottom", "start", "end"):
            getattr(outer, f"set_margin_{side}")(12)
        scroll = Gtk.ScrolledWindow(vexpand=True)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_propagate_natural_height(True)
        scroll.set_min_content_height(320)
        scroll.set_max_content_height(560)
        fields = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        fields.set_margin_end(10)
        dialog.editors = fields
        scroll.set_child(fields)
        outer.append(scroll)
        dialog.set_child(outer)
        safe = lambda value: value.replace(self._effective_key(), "[redacted]") if self._effective_key() else value
        discovery = self._model_discovery[model]
        profile_id, scope, protocol = dialog.scope
        matching = [item for item in self._reasoning_overrides
                    if (item.profile_id, item.endpoint_scope, item.protocol, item.model) == (*dialog.scope, model)]
        saved = lookup_reasoning_override(self._reasoning_overrides, profile_id=profile_id,
            endpoint_scope=scope, protocol=protocol, model=model)
        eligibility = dict(self._editable_reasoning([model]))[model]
        target = eligibility.target
        if isinstance(saved, ReasoningEligibility):
            fields.append(self._caption(safe("This exact scope has duplicate saved controls and blocks testing. "
                                             "Confirm Reset to automatic to remove them, or save one corrected control pair.")))
        elif saved is not None and target is None:
            fields.append(self._caption(safe("This saved control pair is invalid and blocks testing. "
                                             "Correct it, or confirm Reset to automatic to remove the saved pair.")))
        presets = reasoning_presets(protocol)
        dialog.preset_names = presets
        dialog.preset_dropdown = Gtk.DropDown(model=Gtk.StringList.new(list(presets)))
        preset_label = Gtk.Label(label="Control _preset", use_underline=True, xalign=0)
        preset_label.set_mnemonic_widget(dialog.preset_dropdown)
        dialog.preset_dropdown.update_property([Gtk.AccessibleProperty.LABEL], ["Control preset"])
        fields.append(preset_label)
        fields.append(dialog.preset_dropdown)
        fields.append(self._caption("Choose the request shape this endpoint accepts. Low and minimal effort are on. "
                                    "A catalog pair is used only when documented for this protocol; otherwise a protocol-valid candidate is offered."))
        efforts = POSITIVE_EFFORTS
        dialog.efforts = efforts
        dialog.effort_dropdown = Gtk.DropDown(model=Gtk.StringList.new(list(efforts)))
        dialog.effort_label = Gtk.Label(label="On reasoning _effort (positive only)", use_underline=True, xalign=0)
        dialog.effort_label.set_mnemonic_widget(dialog.effort_dropdown)
        dialog.effort_dropdown.update_property([Gtk.AccessibleProperty.LABEL], ["On reasoning effort (positive only)"])
        fields.append(dialog.effort_label)
        fields.append(dialog.effort_dropdown)
        dialog.preview_heading = self._caption("Will send")
        dialog.preview_label = self._caption("")
        dialog.preview_label.add_css_class("monospace")
        dialog.preview_label.set_selectable(True)
        fields.append(dialog.preview_heading)
        fields.append(dialog.preview_label)
        dialog.off_view = Gtk.TextView()
        dialog.on_view = Gtk.TextView()
        dialog.controls_expander = Gtk.Expander(label="Exact request controls (JSON)")
        controls = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        dialog.controls_expander.set_child(controls)
        controls.append(self._caption("Each editor needs one JSON object with one supported reasoning or thinking control. "
                                     "Chat Completions accepts reasoning_effort, reasoning, thinking, enable_thinking, or chat_template_kwargs; "
                                     "Responses accepts only reasoning. Off must disable it; on must enable it or use positive effort. "
                                     "Do not include API keys."))
        fields.append(dialog.controls_expander)
        for label, mnemonic, view in (("Exact off JSON", "Exact o_ff JSON", dialog.off_view),
                                      ("Exact on JSON", "Exact o_n JSON", dialog.on_view)):
            view_label = Gtk.Label(label=mnemonic, use_underline=True, xalign=0)
            view_label.set_mnemonic_widget(view)
            view.update_property([Gtk.AccessibleProperty.LABEL], [label])
            controls.append(view_label)
            view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
            view.set_accepts_tab(False)
            view.add_css_class("monospace")
            editor_scroll = Gtk.ScrolledWindow()
            editor_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            editor_scroll.set_min_content_height(64)
            editor_scroll.set_has_frame(True)
            editor_scroll.set_child(view)
            controls.append(editor_scroll)
        dialog.error_label = self._caption("")
        dialog.error_label.set_focusable(True)
        controls.append(dialog.error_label)
        if matching:
            off, on = matching[0].off_json, matching[0].on_json
        elif target is not None:
            off, on = target.off_json, target.on_json
        else:
            off, on = reasoning_preset_controls("Reasoning enabled", protocol=protocol)
        dialog.off_view.get_buffer().set_text(off)
        dialog.on_view.get_buffer().set_text(on)
        preset = matching_reasoning_preset(off, on, protocol=protocol)
        dialog.preset_dropdown.set_selected(presets.index(preset) if preset in presets else presets.index("Advanced JSON"))
        try:
            on_fields = json.loads(on)
            effort = on_fields.get("reasoning_effort") or on_fields.get("reasoning", {}).get("effort", "high")
        except (ValueError, AttributeError):
            effort = "high"
        dialog.effort_dropdown.set_selected(efforts.index(effort) if effort in efforts else
                                            efforts.index("high") if "high" in efforts else len(efforts) - 1)
        def update_preset(*_: Any, generate: bool = True) -> None:
            name = presets[dialog.preset_dropdown.get_selected()]
            advanced = name == "Advanced JSON"
            uses_effort = name in ("OpenAI effort", "Reasoning effort")
            dialog.off_view.set_editable(advanced)
            dialog.on_view.set_editable(advanced)
            dialog.controls_expander.set_expanded(advanced)
            dialog.effort_dropdown.set_visible(uses_effort)
            dialog.effort_label.set_visible(uses_effort)
            if advanced and generate:
                dialog.off_view.grab_focus()
            if generate and not advanced:
                effort = efforts[dialog.effort_dropdown.get_selected()] if efforts else "high"
                off_value, on_value = reasoning_preset_controls(name, protocol=protocol, effort=effort)
                dialog.off_view.get_buffer().set_text(off_value)
                dialog.on_view.get_buffer().set_text(on_value)
        dialog.preset_dropdown.connect("notify::selected", update_preset)
        dialog.effort_dropdown.connect("notify::selected", update_preset)
        update_preset(generate=False)
        dialog.catalog_expander = Gtk.Expander(label="Catalog and endpoint details (advisory)")
        advisory = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        dialog.catalog_expander.set_child(advisory)
        fields.append(dialog.catalog_expander)
        advisory.append(self._caption(safe(_safe_endpoint(self._base_entry.get_text())) + " · " + self._protocol_label()))
        advisory.append(self._section_label("What the catalog knows"))
        dialog.eligibility_label = self._caption("")
        dialog.eligibility_label.set_wrap(True)
        dialog.eligibility_label.set_text(safe(_reasoning_eligibility_text(eligibility.reason)))
        advisory.append(dialog.eligibility_label)
        if target is not None:
            support = {"off_capable": "Off can be requested", "reasoning_only": "Reasoning cannot be disabled",
                       "unknown": "Support is unknown"}.get(target.support, target.support)
            origin = {"catalog": "Documented catalog pair", "metadata": "Endpoint-advertised pair",
                      "generic": "Exploratory protocol-valid pair", "override": "Saved control override"}.get(target.control_origin, target.control_origin)
            catalog = (f"Catalog revision: {target.catalog_revision}\n"
                       f"Matched ID: {target.canonical_id or 'No exact match'}\n"
                       f"Support: {support}\n"
                       f"Starting control: {origin}\n")
            if target.conditions:
                catalog += f"Conditions: {target.conditions}"
            dialog.catalog_label = self._caption("")
            dialog.catalog_label.set_wrap(True)
            dialog.catalog_label.set_text(safe(catalog))
            advisory.append(dialog.catalog_label)
            dialog.source_links = []
            for index, (url, revision) in enumerate(target.sources, 1):
                uri = safe(_safe_endpoint(url))
                host = urllib.parse.urlsplit(uri).netloc
                link = Gtk.LinkButton.new_with_label(uri, safe(f"Provider source {index} · {host} (retrieved {revision})"))
                link.set_halign(Gtk.Align.START)
                link.get_child().set_wrap(True)
                link.get_child().set_wrap_mode(Pango.WrapMode.WORD_CHAR)
                link.set_tooltip_text(uri)
                advisory.append(link)
                dialog.source_links.append(link)
        advisory.append(self._caption("Catalog support is advisory, not a test result. Unknown or reasoning-only models "
                                     "can still receive an exploratory check. Endpoint availability is separate."))
        advisory.append(self._section_label("Endpoint metadata (advisory)"))
        metadata = self._reading_label("Read-only endpoint capability metadata")
        metadata.set_text(safe("\n".join(discovery.reasoning_claims) or "No endpoint metadata about reasoning controls"))
        dialog.metadata_expander = Gtk.Expander(label="Exact endpoint metadata")
        dialog.metadata_expander.set_child(metadata)
        advisory.append(dialog.metadata_expander)
        if target is not None and target.metadata_disagreement:
            disagreement = self._caption("Support disagreement: " + target.metadata_disagreement)
            disagreement.set_wrap(True)
            advisory.append(disagreement)
        footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        footer.set_halign(Gtk.Align.END)
        cancel = dialog.cancel_button = Gtk.Button(label="Cancel")
        dialog.remove_button = Gtk.Button(label="Reset to automatic")
        dialog.save_button = Gtk.Button(label="Save")
        dialog.save_button.add_css_class("suggested-action")
        for button in (cancel, dialog.remove_button, dialog.save_button):
            footer.append(button)
        outer.append(footer)
        dialog.set_default_widget(cancel)
        cancel.connect("clicked", lambda *_: dialog.close())
        dialog.remove_button.connect("clicked", lambda *_: self._confirm_capability_reset(dialog))
        dialog.save_button.connect("clicked", lambda *_: self._save_capability(dialog))
        dialog.controls_valid = False
        def validate_dialog(*_: Any) -> None:
            def set_save(valid: bool) -> None:
                dialog.controls_valid = valid
                dialog.save_button.set_sensitive(valid and not self._queue_active and not self._fetching
                                                 and not self._replacement_pending
                                                 and dialog.scope == self._discovery_scope())
            off_text, on_text = self._view_text(dialog.off_view), self._view_text(dialog.on_view)
            key = self._effective_key()
            message = ""
            tooltip = None
            if key and any(key in value for value in (off_text, on_text)):
                message = "Do not include API keys in reasoning controls"
            else:
                try:
                    off, on = validate_reasoning_controls(off_text, on_text, protocol=dialog.scope[2])
                except ValueError as exc:
                    exact = str(exc)
                    editor = exact.split(":", 1)[0]
                    if editor not in ("Off controls", "On controls"):
                        editor = "Off/on controls"
                    message = f"{editor}: correct the JSON controls below."
                    tooltip = exact
                else:
                    set_save(True)
                    dialog.error_label.remove_css_class("error")
                    dialog.error_label.set_text("")
                    dialog.error_label.set_tooltip_text(None)
                    dialog.preview_label.set_text(f"Off: {off}\nOn: {on}")
                    return
            set_save(False)
            dialog.error_label.add_css_class("error")
            dialog.error_label.set_text(message)
            dialog.error_label.set_tooltip_text(tooltip)
            dialog.preview_label.set_text("Will not send: correct the JSON controls below.")
        for view in (dialog.off_view, dialog.on_view):
            view.get_buffer().connect("changed", validate_dialog)
        validate_dialog()
        def close(*_: Any) -> bool:
            self._capability_dialog = None
            return False
        dialog.connect("close-request", close)
        escape = Gtk.ShortcutController()
        escape.add_shortcut(Gtk.Shortcut.new(Gtk.ShortcutTrigger.parse_string("Escape"),
            Gtk.CallbackAction.new(lambda *_: (dialog.close(), True)[1])))
        dialog.add_controller(escape)
        self._capability_dialog = dialog
        self._update_reasoning_models()
        dialog.present()
        cancel.grab_focus()

    def _confirm_capability_reset(self, dialog: Gtk.Window) -> None:
        if self._capability_dialog is not dialog or not dialog.remove_button.get_sensitive():
            return
        alert = Gtk.AlertDialog()
        alert.set_message("Reset reasoning controls to automatic?")
        alert.set_detail("The saved control pair for the exact profile, endpoint, protocol, and model scope will be removed. Automatic controls will be used next.")
        alert.set_buttons(["Cancel", "Reset"])
        alert.set_cancel_button(0)
        alert.set_default_button(0)
        alert.choose(dialog, None, lambda _alert, result: self._on_capability_reset_choice(dialog, alert, result))

    def _on_capability_reset_choice(self, dialog: Gtk.Window, alert: Gtk.AlertDialog, result: Any) -> None:
        try:
            choice = alert.choose_finish(result)
        except GLib.Error:
            return
        if choice == 1:
            self._save_capability(dialog, remove=True)

    def _save_capability(self, dialog: Gtk.Window, *, remove: bool = False) -> None:
        if self._capability_dialog is not dialog:
            return
        def error(message: str) -> None:
            key = self._effective_key()
            message = message.replace(key, "[redacted]") if key else message
            dialog.error_label.add_css_class("error")
            dialog.error_label.set_text(message)
            dialog.error_label.set_tooltip_text(None)
            dialog.controls_expander.set_expanded(True)
            dialog.error_label.grab_focus()
            self._announce_status(message)
        if self._queue_active or self._fetching or self._replacement_pending or dialog.scope != self._discovery_scope() or self._models_scope != dialog.scope:
            error("Connection changed; fetch models again")
            return
        overrides = tuple(item for item in self._reasoning_overrides
                          if (item.profile_id, item.endpoint_scope, item.protocol, item.model) != (*dialog.scope, dialog.model_id))
        if remove and overrides == self._reasoning_overrides:
            return
        if not remove:
            try:
                off_text, on_text = self._view_text(dialog.off_view), self._view_text(dialog.on_view)
                key = self._effective_key()
                if key and any(key in value for value in (off_text, on_text)):
                    raise ValueError("Do not include API keys in reasoning controls")
                off, on = validate_reasoning_controls(off_text, on_text, protocol=dialog.scope[2])
                overrides += (ReasoningOverride(*dialog.scope, dialog.model_id, off, on),)
            except ValueError as exc:
                error(str(exc))
                return
        previous = self._reasoning_overrides
        previous_config = self._last_config
        self._reasoning_overrides = overrides
        if not self._save_config():
            self._reasoning_overrides = previous
            self._last_config = previous_config
            error(self._connection_status.get_text())
            self._update_controls()
            return
        self._update_controls()
        dialog.close()

    @staticmethod
    def _view_text(view: Gtk.TextView) -> str:
        buffer = view.get_buffer()
        return buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True)

    def _has_results(self, mode: str) -> bool:
        if mode == "latency":
            return bool(self._records)
        if mode == "fingerprints":
            return bool(self._detection_results)
        return self._snapshots["reasoning"] is not None

    def _build_reasoning_page(self) -> None:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        for side in ("top", "bottom", "start", "end"):
            getattr(page, f"set_margin_{side}")(12)
        acceptance_explanation = ("Accepted means HTTP 200, not that the control was honored. "
                                  "Rejected means HTTP 400/422; another request field may be responsible. "
                                  "Missing telemetry is inconclusive.")
        self._reasoning_progress = Gtk.ProgressBar()
        self._reasoning_progress.set_show_text(False)
        self._reasoning_progress.set_visible(False)
        self._reasoning_progress.update_property([Gtk.AccessibleProperty.LABEL], ["Reasoning check progress"])
        self._reasoning_progress_count = self._caption("")
        self._reasoning_progress_count.set_visible(False)
        self._reasoning_status = self._caption("")
        self._reasoning_status.set_focusable(True)
        page.append(self._reasoning_progress_count)
        page.append(self._reasoning_progress)
        page.append(self._reasoning_status)
        self._reasoning_finding_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self._reasoning_finding_heading = self._section_label("")
        self._reasoning_finding_heading.set_wrap(True)
        self._reasoning_finding_heading.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._reasoning_finding_heading.set_selectable(True)
        self._reasoning_control_heading = self._caption("")
        self._reasoning_interpretation = self._caption("")
        self._reasoning_interpretation.set_selectable(True)
        self._reasoning_interpretation.set_focusable(True)
        for widget in (self._reasoning_finding_heading, self._reasoning_control_heading, self._reasoning_interpretation):
            self._reasoning_finding_box.append(widget)
        self._reasoning_finding_box.set_visible(False)
        self._result_context(page, "reasoning")
        self._reasoning_content_stack, self._reasoning_setup_button, self._reasoning_waiting = self._result_empty_state(
            page, "reasoning", "No reasoning results yet",
            "Check reasoning-off controls and inspect the endpoint's reported evidence.", "Set up reasoning check")
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self._result_contents["reasoning"] = content
        self._reasoning_content_stack.add_named(content, "content")
        header = Gtk.Grid(column_spacing=8)
        for index, title in enumerate(("Model / control", "Off", "On", "Exploratory controls")):
            label = self._caption(title)
            label.set_width_chars(REASONING_MODEL_WIDTHS[index])
            label.set_max_width_chars(REASONING_MODEL_WIDTHS[index])
            label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            label.set_tooltip_text(acceptance_explanation)
            label.set_hexpand(index == 0)
            header.attach(label, index, 0, 1, 1)
        header.set_margin_end(10)
        self._reasoning_list = Gtk.ListBox()
        self._reasoning_list.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self._reasoning_list.update_property([Gtk.AccessibleProperty.LABEL], ["Reasoning results"])
        self._reasoning_list.connect("row-selected", self._on_reasoning_selected)
        results_scroll = Gtk.ScrolledWindow(vexpand=True)
        results_scroll.set_child(self._reasoning_list)
        reading = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        reading.append(self._reasoning_finding_box)
        self._reasoning_variants_expander = Gtk.Expander(label="Compare control variants (0)")
        comparison = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        variant_header = Gtk.Grid(column_spacing=8)
        for index, title in enumerate(("Control", "Off", "On", "Requests sent")):
            label = self._caption(title)
            label.set_width_chars(REASONING_VARIANT_WIDTHS[index])
            label.set_max_width_chars(REASONING_VARIANT_WIDTHS[index])
            label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            label.set_hexpand(index == 0)
            variant_header.attach(label, index, 0, 1, 1)
        variant_header.set_margin_end(10)
        self._reasoning_variant_list = Gtk.ListBox()
        self._reasoning_variant_list.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self._reasoning_variant_list.update_property([Gtk.AccessibleProperty.LABEL], ["Control variants for selected model"])
        self._reasoning_variant_list.connect("row-selected", self._on_reasoning_variant_selected)
        variant_scroll = Gtk.ScrolledWindow()
        variant_scroll.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.ALWAYS)
        variant_scroll.set_overlay_scrolling(False)
        variant_scroll.set_min_content_height(150)
        variant_scroll.set_max_content_height(REASONING_VARIANT_MAX_HEIGHT)
        variant_scroll.set_propagate_natural_height(True)
        variant_scroll.set_child(self._reasoning_variant_list)
        variant_adjustment = Gtk.Adjustment()
        variant_scroll.set_hadjustment(variant_adjustment)
        variant_header_scroll = Gtk.ScrolledWindow(hadjustment=variant_adjustment)
        variant_header_scroll.set_policy(Gtk.PolicyType.EXTERNAL, Gtk.PolicyType.NEVER)
        variant_header_scroll.set_child(variant_header)
        comparison.append(variant_header_scroll)
        comparison.append(variant_scroll)
        comparison.append(self._caption("Scroll to compare all control variants."))
        self._reasoning_variants_expander.set_child(comparison)
        reading.append(self._reasoning_variants_expander)
        self._reasoning_detail_label = self._reading_label("Reasoning request details")
        self._reasoning_technical_label = self._reading_label("Frozen reasoning controls and catalog provenance")
        self._reasoning_technical = Gtk.Expander(label="Technical details")
        self._reasoning_technical.set_child(self._reasoning_technical_label)
        self._reasoning_evidence_expander = Gtk.Expander(label="Request evidence (6 planned checks)")
        self._reasoning_evidence_expander.set_child(self._reasoning_detail_label)
        reading.append(self._reasoning_evidence_expander)
        reading.append(self._reasoning_technical)
        self._reasoning_reading_scroll = Gtk.ScrolledWindow(vexpand=True)
        self._reasoning_reading_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self._reasoning_reading_scroll.set_min_content_height(64)
        self._reasoning_reading_scroll.set_has_frame(False)
        self._reasoning_reading_scroll.set_child(reading)
        self._result_panes("reasoning", content, header, results_scroll, self._reasoning_reading_scroll, None)
        self._reasoning_content_stack.set_visible_child_name("empty")
        self._stack.add_titled(page, "reasoning", "Reasoning")

    def _redact_reasoning(self, text: str) -> str:
        return text.replace(self._reasoning_key, "[redacted]") if self._reasoning_key else text

    def _start_reasoning(self, base_url: str, models: list[str]) -> None:
        eligibility = self._editable_reasoning(models)
        targets = tuple(value.target for _, value in eligibility if value.target is not None)
        if not targets or self._models_scope != self._discovery_scope():
            self._update_controls()
            return
        config = ReasoningConfig(max_tokens=self._reasoning_max_tokens_spin.get_value_as_int(),
                                 timeout_s=float(self._reasoning_timeout_spin.get_value()), protocol=self._protocol_value(),
                                 sweep=self._reasoning_sweep_check.get_active())
        variants = {target.model: reasoning_variants(target, protocol=config.protocol, sweep=config.sweep) for target in targets}
        planned = sum(len(pairs) * len(PROMPTS) * 2 for pairs in variants.values())
        self._reasoning_key = self._effective_key()
        # Redact again at the final presentation boundary; worker results are independently redacted.
        self._reasoning_eligibility = tuple((self._redact_reasoning(model), replace(value,
            reason=self._redact_reasoning(value.reason), target=replace(value.target,
                model=self._redact_reasoning(value.target.model),
                off_json=self._redact_reasoning(value.target.off_json),
                on_json=self._redact_reasoning(value.target.on_json),
                conditions=self._redact_reasoning(value.target.conditions),
                metadata_json=self._redact_reasoning(value.target.metadata_json),
                metadata_disagreement=self._redact_reasoning(value.target.metadata_disagreement),
                sources=tuple((self._redact_reasoning(url), self._redact_reasoning(revision))
                              for url, revision in value.target.sources)) if value.target else None))
            for model, value in eligibility)
        self._reasoning_variants = {
            self._redact_reasoning(model): tuple(ReasoningVariant(
                off_json=self._redact_reasoning(pair.off_json), on_json=self._redact_reasoning(pair.on_json)) for pair in pairs)
            for model, pairs in variants.items()
        }
        settings = self._current_test_settings("reasoning")
        self._capture_snapshot("reasoning", self._redact_reasoning(_safe_endpoint(base_url)),
                               [self._redact_reasoning(model) for model in models],
                               tuple((self._redact_reasoning(name), self._redact_reasoning(value) if isinstance(value, str) else value)
                                     for name, value in settings))
        snapshot = self._snapshots["reasoning"]
        self._snapshots["reasoning"] = replace(snapshot, profile_name=self._redact_reasoning(snapshot.profile_name))
        summary, _, detail = self._provenance["reasoning"]
        summary.set_text(self._redact_reasoning(summary.get_text()))
        summary.set_tooltip_text(summary.get_text())
        detail.set_text(self._redact_reasoning(detail.get_text()))
        self._reasoning_attempts = []
        self._selected_reasoning_variant = None
        self._selected_reasoning_model = None
        self._reasoning_variants_expander.set_expanded(False)
        self._reasoning_evidence_expander.set_expanded(False)
        self._reasoning_detail_label.set_text("")
        self._reasoning_technical_label.set_text("")
        self._reasoning_technical.set_expanded(False)
        self._reset_waiting_queue("reasoning", [model for model, _ in self._reasoning_eligibility])
        for model, value in self._reasoning_eligibility:
            if value.target is None:
                self._update_waiting_model("reasoning", model, f"Not run · {_reasoning_eligibility_text(value.reason)}")
        self._stop_event.clear()
        self._queue_generation += 1
        self._queue_active = True
        self._set_reasoning_progress(0, planned)
        self._reasoning_progress.set_visible(True)
        self._reasoning_progress_count.set_visible(True)
        self._reasoning_status.set_text("Starting reasoning check…")
        self._stack.set_visible_child_name("reasoning")
        self._rebuild_reasoning()
        self._update_controls()
        self._reasoning_status.grab_focus()
        self._announce_status("Starting reasoning check…")
        threading.Thread(target=self._run_reasoning_worker, args=(targets, base_url, self._reasoning_key, config), daemon=True).start()

    def _run_reasoning_worker(self, targets: tuple[ReasoningTarget, ...], base_url: str, api_key: str,
                              config: ReasoningConfig) -> None:
        generation = self._queue_generation
        try:
            with httpx.Client(trust_env=True, follow_redirects=False) as client:
                run_reasoning_queue(client, targets, base_url=base_url, api_key=api_key, config=config,
                                    emit=lambda progress: self._events.put(("reasoning_progress", progress)), stop=self._stop_event)
        except Exception as exc:
            message = _error_text(exc)
            self._events.put(("reasoning_error", message.replace(api_key, "[redacted]") if api_key else message))
        finally:
            self._events.put(("reasoning_exit", generation))

    def _set_reasoning_progress(self, completed: int, total: int) -> None:
        sent = sum(attempt.result is not None for attempt in self._reasoning_attempts)
        skipped = sum(bool(attempt.skip_reason) for attempt in self._reasoning_attempts)
        text = (f"{completed} of {_count_text(total, 'check')} resolved · "
                f"{_count_text(sent, 'request')} sent · {_count_text(skipped, 'check')} skipped")
        self._reasoning_progress.set_fraction(completed / total if total else 0)
        self._reasoning_progress.set_text(text)
        self._reasoning_progress_count.set_text(text)

    def _handle_reasoning_progress(self, progress: ReasoningProgress) -> None:
        model = self._redact_reasoning(progress.model) if progress.model else None
        if progress.attempt is not None:
            attempt = progress.attempt
            result = attempt.result
            if result is not None:
                result = replace(result, content=self._redact_reasoning(result.content),
                                 reasoning=self._redact_reasoning(result.reasoning),
                                 error=self._redact_reasoning(result.error) if result.error else result.error,
                                 finish_reason=self._redact_reasoning(result.finish_reason) if result.finish_reason else result.finish_reason,
                                 reasoning_signals=tuple(self._redact_reasoning(signal) for signal in result.reasoning_signals))
            self._reasoning_attempts.append(replace(attempt, model=self._redact_reasoning(attempt.model), result=result,
                                                   skip_reason=self._redact_reasoning(attempt.skip_reason)))
        self._set_reasoning_progress(progress.completed, progress.total)
        if progress.kind == "model_started":
            self._update_waiting_model("reasoning", model, "Running")
        elif progress.kind == "probe_started":
            variant_text = f"variant {progress.variant_index + 1} of {len(self._reasoning_variants[model])}"
            message = f"{model} · {variant_text} · prompt {progress.prompt_index} · {progress.mode}. Waiting for the response…"
            self._reasoning_status.set_text(self._redact_reasoning(message))
            self._update_waiting_model("reasoning", model, f"Running {variant_text} · prompt {progress.prompt_index} · {progress.mode}")
        elif progress.kind == "probe_finished":
            self._rebuild_reasoning()
        elif progress.kind == "queue_done":
            self._finish_reasoning(progress.reason)

    def _finish_reasoning(self, reason: str, error: str = "") -> None:
        self._queue_active = False
        self._finish_waiting_queue("reasoning", reason)
        if reason == "stopped":
            message = "Stopped. Completed checks and partial responses are kept below."
        elif reason == "error":
            message = f"Reasoning check failed: {error}. Completed checks and partial responses are kept below."
        elif any(attempt.result is not None and attempt.result.status not in ("ok", "cancelled")
                 for attempt in self._reasoning_attempts):
            message = ("Finished with request errors. Later controls were still tested. "
                       "Select a model to review its controls and reported evidence.")
        else:
            message = "Finished. Select a model to review its controls and reported evidence."
        sent = sum(attempt.result is not None for attempt in self._reasoning_attempts)
        snapshot = self._snapshots["reasoning"]
        planned = next((int(value) for name, value in snapshot.settings if name == "Requests planned"), None) if snapshot else None
        if planned is None:
            planned = sum(len(pairs) * 6 for pairs in self._reasoning_variants.values())
        message += f" {sent} of {planned} requests sent."
        self._reasoning_status.set_text(self._redact_reasoning(message))
        self._reasoning_progress.set_visible(False)
        self._reasoning_progress_count.set_visible(False)
        self._rebuild_reasoning()
        self._update_controls()
        self._announce_status(self._reasoning_status.get_text())

    def _rebuild_reasoning(self) -> None:
        selected = self._selected_reasoning_variant
        self._reasoning_summaries = {(summary.model, summary.variant_index): summary
            for summary in summarize_reasoning(self._reasoning_attempts, self._reasoning_variants)}
        child = self._reasoning_list.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            self._reasoning_list.remove(child)
            child = next_child
        self._reasoning_model_rows = {}
        for model, pairs in self._reasoning_variants.items():
            summary = self._reasoning_summaries[(model, 0)]
            exploratory = len(pairs) - 1
            sent = sum(attempt.result is not None for attempt in self._reasoning_attempts
                       if attempt.model == model and attempt.variant_index > 0)
            full = f"{_count_text(exploratory, 'exploratory control')} planned · {_count_text(sent, 'request')} sent"
            row = self._reasoning_summary_row(summary, f"{model}\n{self._reasoning_variant_name(pairs[0], 0)}",
                                              full, model_row=True, scope_full=full)
            self._reasoning_model_rows[model] = row
            self._reasoning_list.append(row)
        self._selected_reasoning_variant = selected if selected in self._reasoning_summaries else None
        row = self._reasoning_model_rows.get(self._selected_reasoning_model)
        if row is None and self._reasoning_model_rows:
            row = next(iter(self._reasoning_model_rows.values()))
        if row is not None:
            self._reasoning_list.select_row(row)
        else:
            self._reasoning_rows = {}
            self._selected_reasoning_model = None
            self._selected_reasoning_variant = None
            self._reasoning_finding_box.set_visible(False)
        self._show_result_state("reasoning", bool(self._reasoning_model_rows), self._queue_active)
        self._fit_result_panes("reasoning")

    def _reasoning_variant_name(self, pair: ReasoningVariant, index: int) -> str:
        labels = {"reasoning_effort": "Reasoning effort", "reasoning.effort": "Reasoning effort",
                  "reasoning.enabled": "Reasoning enabled", "thinking.type": "Thinking type",
                  "enable_thinking": "Thinking enabled", "chat_template_kwargs.enable_thinking": "Template thinking enabled",
                  "chat_template_kwargs.thinking": "Template thinking"}
        def fields(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
            result = {}
            for name, item in value.items():
                path = prefix + name
                if isinstance(item, dict):
                    result.update(fields(item, path + "."))
                else:
                    result[path] = item
            return result
        origin = "Configured control" if index == 0 else f"Exploratory control {index}"
        try:
            off, on = fields(json.loads(pair.off_json)), fields(json.loads(pair.on_json))
        except json.JSONDecodeError:
            return self._redact_reasoning(f"{origin} · Redacted request controls (exact values in Technical details)")
        paths = tuple(dict.fromkeys((*off, *on)))
        controls = "; ".join(f"{labels.get(path, 'Request control')} ({path}): "
                             f"off {json.dumps(off[path], ensure_ascii=False) if path in off else 'not set'} → "
                             f"on {json.dumps(on[path], ensure_ascii=False) if path in on else 'not set'}" for path in paths)
        return self._redact_reasoning(f"{origin} · {controls}")

    def _reasoning_summary_row(self, summary: ReasoningSummary, title: str, scope: str, *, model_row: bool = False,
                               scope_full: str | None = None) -> Gtk.ListBoxRow:
        row = Gtk.ListBoxRow()
        row.model_name, row.variant_index, row.summary = summary.model, summary.variant_index, summary
        grid = Gtk.Grid(column_spacing=8)
        grid.set_margin_end(10)
        widths = REASONING_MODEL_WIDTHS if model_row else REASONING_VARIANT_WIDTHS
        values = (title, _reasoning_direction_cell(summary.off_acceptance, summary.off_status),
                  _reasoning_direction_cell(summary.on_acceptance, summary.on_status), scope)
        for column, value in enumerate(values):
            label = self._caption(value)
            label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            label.set_selectable(False)
            label.set_width_chars(widths[column])
            label.set_max_width_chars(widths[column])
            label.set_hexpand(column == 0)
            label.set_tooltip_text(scope_full or value if column == 3 else value)
            grid.attach(label, column, 0, 1, 1)
        row.set_child(grid)
        origin = self._reasoning_variant_name(self._reasoning_variants[summary.model][summary.variant_index], summary.variant_index)
        row.update_property([Gtk.AccessibleProperty.LABEL],
            [f"{summary.model}: {origin}. Off acceptance: {summary.off_acceptance}. On acceptance: {summary.on_acceptance}. "
             f"Off finding: {summary.off_status}. On finding: {summary.on_status}. {summary.attempted} of 6 requests sent. "
             f"Checks resolved: {summary.resolved}/6. {scope_full or scope}."])
        return row

    def _on_reasoning_selected(self, _list: Gtk.ListBox, row: Gtk.ListBoxRow | None) -> None:
        if row is None:
            self._reasoning_finding_box.set_visible(False)
            self._reasoning_variants_expander.set_visible(False)
            return
        model = row.model_name
        if model != self._selected_reasoning_model:
            self._selected_reasoning_variant = (model, 0)
        self._selected_reasoning_model = model
        child = self._reasoning_variant_list.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            self._reasoning_variant_list.remove(child)
            child = next_child
        self._reasoning_rows = {}
        for index in range(len(self._reasoning_variants[model])):
            summary = self._reasoning_summaries[(model, index)]
            name = self._reasoning_variant_name(self._reasoning_variants[model][index], index)
            variant_row = self._reasoning_summary_row(summary, name, f"{summary.attempted}/6")
            self._reasoning_variant_list.append(variant_row)
            self._reasoning_rows[(model, index)] = variant_row
        count = len(self._reasoning_variants[model])
        self._reasoning_variants_expander.set_label(f"Compare {_count_text(count, 'control variant')}")
        self._reasoning_variants_expander.set_visible(count > 1)
        selected = self._reasoning_rows.get(self._selected_reasoning_variant, self._reasoning_rows[(model, 0)])
        self._reasoning_variant_list.select_row(selected)

    def _on_reasoning_variant_selected(self, _list: Gtk.ListBox, row: Gtk.ListBoxRow | None) -> None:
        if row is not None:
            self._selected_reasoning_variant = (row.model_name, row.variant_index)
            self._render_reasoning_detail(row.model_name, row.variant_index)

    def _render_reasoning_detail(self, model: str, variant_index: int) -> None:
        summary = self._reasoning_summaries[(model, variant_index)]
        pair = self._reasoning_variants[model][variant_index]
        origin = "Configured control" if variant_index == 0 else f"Exploratory control {variant_index}"
        self._reasoning_finding_heading.set_text(model)
        self._reasoning_control_heading.set_text(self._reasoning_variant_name(pair, variant_index))
        self._reasoning_interpretation.set_text(self._redact_reasoning(
            f"Off: {_reasoning_finding_text(summary.off_status, 'off')}\n"
            f"On: {_reasoning_finding_text(summary.on_status, 'on')}\n"
            f"Off acceptance: {summary.off_acceptance} · On acceptance: {summary.on_acceptance}. "
            "Accepted means HTTP 200, not that the control was honored.\n"
            "Reported evidence does not prove hidden internal state or verify effort amounts."))
        self._reasoning_finding_box.set_visible(True)
        attempts = {(attempt.prompt_index, attempt.mode): attempt for attempt in self._reasoning_attempts
                    if attempt.model == model and attempt.variant_index == variant_index}
        lines = [f"Off acceptance: {summary.off_acceptance}", f"On acceptance: {summary.on_acceptance}"]
        for mode in ("off", "on"):
            counts = {key: 0 for key in ("accepted", "rejected", "unknown", "skipped", "not run")}
            for index in range(1, 4):
                attempt = attempts.get((index, mode))
                key = "not run" if attempt is None else "skipped" if attempt.result is None else classify_reasoning_acceptance(attempt.result).lower()
                counts[key] += 1
            lines.append(f"{mode.capitalize()} acceptance counts: " + " · ".join(f"{key}: {value}" for key, value in counts.items()))
        for mode in ("off", "on"):
            counts = {key: 0 for key in ("observed", "zero", "unknown", "skipped", "not run")}
            for index in range(1, 4):
                attempt = attempts.get((index, mode))
                key = "not run" if attempt is None else "skipped" if attempt.result is None else classify_reasoning_result(attempt.result)
                counts["unknown" if key == "rejected" else key] += 1
            lines.append(f"{mode.capitalize()} evidence: " + " · ".join(f"{key}: {value}" for key, value in counts.items()))
        for index, prompt in enumerate(PROMPTS, 1):
            for mode in ("off", "on"):
                lines.extend(("", f"Prompt {index} · {mode}", prompt))
                attempt = attempts.get((index, mode))
                if attempt is None:
                    lines.append("Not run")
                elif attempt.result is None:
                    lines.append("Skipped: " + attempt.skip_reason)
                else:
                    result = attempt.result
                    lines.extend((f"Acceptance: {classify_reasoning_acceptance(result)}", f"Evidence: {classify_reasoning_result(result)}",
                        "Answer: " + (result.content or "Unavailable"), "Reasoning: " + (result.reasoning or "Unavailable"),
                        f"Reasoning-token count: {'Unavailable' if result.reasoning_tokens is None else result.reasoning_tokens}",
                        "Signal sources: " + (", ".join(result.reasoning_signals) or "None reported"),
                        f"Stream complete: {result.stream_complete} · Refused: {result.refused}",
                        f"HTTP: {result.http_status if result.http_status is not None else 'Unavailable'} · Status: {_human_run_status(result.status)}",
                        f"Finish reason: {result.finish_reason or 'Unavailable'}", f"Error: {result.error or 'None'}"))
        self._reasoning_detail_label.set_text(self._redact_reasoning("\n".join(lines)))
        target = dict(self._reasoning_eligibility)[model].target
        sources = "\n".join(f"{url} (retrieved {revision})" for url, revision in target.sources) or "None recorded"
        self._reasoning_technical_label.set_text(self._redact_reasoning(
            f"Catalog revision: {target.catalog_revision}\n"
            f"Matched catalog ID: {target.canonical_id or 'No exact match'}\n"
            f"Catalog support: {target.support}\n"
            f"Starting control: {target.control_origin}\n"
            f"Conditions: {target.conditions or 'None recorded'}\n"
            f"Sources:\n{sources}\n"
            f"Metadata disagreement: {target.metadata_disagreement or 'None'}\n"
            f"Variant: {origin}\nOff JSON: {pair.off_json}\nOn JSON: {pair.on_json}"))
    def _build_results_page(self) -> None:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        page.set_margin_top(12)
        page.set_margin_bottom(12)
        page.set_margin_start(12)
        page.set_margin_end(12)

        self._progress = Gtk.ProgressBar()
        self._progress.set_show_text(False)
        self._progress.set_visible(False)
        self._progress.update_property([Gtk.AccessibleProperty.LABEL], ["Speed comparison progress"])
        self._progress_count = self._caption("")
        self._progress_count.set_visible(False)
        self._progress_bindings = [
            self._progress.bind_property("text", self._progress_count, "label", GObject.BindingFlags.SYNC_CREATE),
            self._progress.bind_property("visible", self._progress_count, "visible", GObject.BindingFlags.SYNC_CREATE),
        ]
        self._run_status = self._caption("")
        self._run_status.set_focusable(True)
        page.append(self._progress_count)
        page.append(self._progress)
        page.append(self._run_status)
        self._result_context(page, "latency")
        self._results_content_stack, self._results_setup_button, self._results_waiting = self._result_empty_state(
            page, "latency", "No speed results yet",
            "Repeat one prompt to compare how quickly models start and finish responding. "
            "This measures responsiveness, not answer quality.", "Set up speed comparison"
        )
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        content.append(self._caption("Client-observed values; — means unavailable. Network and proxy buffering included."))
        self._result_contents["latency"] = content
        self._results_content_stack.add_named(content, "content")
        timings = Gtk.Expander(label="What the timings mean")
        timings.set_child(self._caption(
            "Time to first text is the wait until content or reasoning arrives. First byte is "
            "the wait until any response-body data arrives, which need not be text. Total duration "
            "includes waiting and streaming. Tokens/s uses the server's completion token count "
            "divided by total duration; without that count it is unavailable. Stream-gap p95 is "
            "the delay below which 95% of gaps between text events fall, not individual token "
            "timing. Model summaries use the median of successful runs' measurements."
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
        self._results_list.update_property([Gtk.AccessibleProperty.LABEL], ["Speed comparison results"])
        results_scroll = Gtk.ScrolledWindow()
        results_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        results_scroll.set_vexpand(True)
        results_scroll.set_child(self._results_list)

        self._detail_label = self._reading_label("Speed comparison details")
        self._detail_label.remove_css_class("monospace")
        self._speed_technical_label = self._reading_label("Speed comparison technical details")
        reading = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self._speed_interpretation = self._caption("")
        self._speed_interpretation.set_focusable(True)
        self._speed_finding_heading = self._section_label("")
        self._speed_finding_heading.set_wrap(True)
        self._speed_finding_heading.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._speed_finding_heading.set_selectable(True)
        reading.append(self._speed_finding_heading)
        reading.append(self._speed_interpretation)
        reading.append(self._detail_label)
        self._speed_technical = Gtk.Expander(label="Technical details")
        self._speed_technical.set_child(self._speed_technical_label)
        reading.append(self._speed_technical)
        self._speed_reading_scroll = Gtk.ScrolledWindow()
        self._speed_reading_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self._speed_reading_scroll.set_vexpand(True)
        self._speed_reading_scroll.set_min_content_height(64)
        self._speed_reading_scroll.set_has_frame(False)
        self._speed_reading_scroll.set_child(reading)

        self._result_panes("latency", content, header_grid, results_scroll, self._speed_reading_scroll, None)
        self._results_content_stack.set_visible_child_name("empty")
        self._stack.add_titled(page, "results", "Speed")

    def _on_test_type_selected(self, _dropdown: Gtk.DropDown, _pspec: Any) -> None:
        mode = self._test_type_value()
        self._test_stack.set_visible_child_name(mode)
        self._stop_button.set_tooltip_text(
            "Stop the detector and keep completed models." if mode == "fingerprints"
            else "Stop after the current stream chunk."
        )
        self._start_button.set_label({"fingerprints": "Start fingerprint detection",
                                     "latency": "Start speed comparison",
                                     "reasoning": "Start reasoning check"}[mode])
        self._mode_hint.set_text({
            "fingerprints": "Compares number sequences from each selected model with a fixed fingerprint library. "
                            "It suggests candidates, not a verified identity.",
            "latency": "Repeats one prompt to measure how quickly responses start and stream. "
                       "It does not judge answer quality.",
            "reasoning": "Checks reasoning-off and on controls for every selected model with valid controls. "
                         "Accepted requests and reported evidence cannot prove hidden internal state or actual effort.",
        }[mode])
        self._key_entry.set_property("placeholder-text",
            "Required for fingerprint detection" if mode == "fingerprints" else "Optional for local servers")
        self._show_key_status()
        self._sync_connection_readiness()
        self._update_controls()
    def _build_fingerprints_page(self) -> None:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        page.set_margin_top(12)
        page.set_margin_bottom(12)
        page.set_margin_start(12)
        page.set_margin_end(12)
        self._fp_progress = Gtk.ProgressBar()
        self._fp_progress.set_show_text(False)
        self._fp_progress.set_visible(False)
        self._fp_progress.update_property([Gtk.AccessibleProperty.LABEL], ["Fingerprint detection progress"])
        self._fp_progress_count = self._caption("")
        self._fp_progress_count.set_visible(False)
        self._fp_progress_bindings = [
            self._fp_progress.bind_property("text", self._fp_progress_count, "label", GObject.BindingFlags.SYNC_CREATE),
            self._fp_progress.bind_property("visible", self._fp_progress_count, "visible", GObject.BindingFlags.SYNC_CREATE),
        ]
        self._fp_status = self._caption("")
        self._fp_status.set_focusable(True)
        page.append(self._fp_progress_count)
        page.append(self._fp_progress)
        page.append(self._fp_status)
        self._fp_finding_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self._fp_finding_heading = self._section_label("")
        self._fp_finding_heading.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._fp_finding_probability = self._caption("")
        self._fp_interpretation = self._caption("")
        self._fp_interpretation.set_focusable(True)
        for widget in (self._fp_finding_heading, self._fp_finding_probability, self._fp_interpretation):
            widget.set_wrap(True)
            widget.set_selectable(True)
            self._fp_finding_box.append(widget)
        self._fp_calibration_expander = Gtk.Expander(label="How to interpret fingerprint rankings")
        self._fp_calibration_expander.set_child(self._caption(
            "Rankings compare replies with a fixed fingerprint library of known model fingerprints; "
            "they do not verify the endpoint's identity. A probability needs three valid samples and "
            "a calibrated ranking. Calibration converts a candidate's score into a probability among "
            "the models in that library, not among all possible models."))
        self._fp_finding_box.append(self._fp_calibration_expander)
        self._fp_finding_box.set_visible(False)
        self._result_context(page, "fingerprints")
        self._fp_content_stack, self._fp_setup_button, self._fp_waiting = self._result_empty_state(
            page, "fingerprints", "No fingerprint results yet",
            "Compare number sequences with a fixed fingerprint library to investigate which model "
            "an endpoint might serve.",
            "Set up fingerprint detection"
        )
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self._result_contents["fingerprints"] = content
        self._fp_content_stack.add_named(content, "content")
        header = Gtk.Grid(column_spacing=8)
        header.set_margin_start(6)
        header.set_margin_end(6)
        for column, title in enumerate((
            "Model", "Rounds scored", "Latest candidate", "Evidence status", "Probability\nwithin library"
        )):
            label = Gtk.Label(label=title, xalign=0 if column == 0 else 1)
            label.set_width_chars(FINGERPRINT_COLUMN_WIDTHS[column])
            label.set_hexpand(column == 0)
            tooltips = ("Endpoint model being tested.", "Rounds producing a ranking / requested rounds.",
                        "First candidate in the latest scored round.",
                        "Whether the retained ranking is complete, partial, or unsuitable for a probability.",
                        "Probability within the fingerprint library; unavailable without three valid samples and a calibrated ranking. Calibration converts a candidate's score into a probability among the models in that library, not among all possible models.")
            label.set_tooltip_text(tooltips[column])
            if column == 4:
                label.update_property([Gtk.AccessibleProperty.LABEL], ["Probability within the fingerprint library"])
            header.attach(label, column, 0, 1, 1)
        self._fp_list = Gtk.ListBox()
        self._fp_list.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self._fp_list.connect("row-selected", self._on_detection_selected)
        self._fp_list.update_property([Gtk.AccessibleProperty.LABEL], ["Fingerprint detection results"])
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
        detail_scroll = Gtk.ScrolledWindow(vexpand=True)
        detail_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        detail_scroll.set_min_content_height(64)
        detail_scroll.set_has_frame(False)
        evidence = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        evidence.append(self._fp_finding_box)
        self._fp_failures = self._caption("")
        self._fp_failures.set_focusable(True)
        self._fp_failures.set_visible(False)
        evidence.append(self._fp_failures)
        self._fp_technical = Gtk.Expander(label="Technical details")
        self._fp_technical.set_child(detail)
        self._fp_technical.connect("notify::expanded", lambda *_: self._fit_result_panes("fingerprints"))
        evidence.append(self._fp_technical)
        detail_scroll.set_child(evidence)
        self._result_panes("fingerprints", content, header, results_scroll, detail_scroll, None)
        self._fp_content_stack.set_visible_child_name("empty")
        self._stack.add_titled(page, "fingerprints", "Fingerprint")

    def _result_empty_state(
        self, page: Gtk.Box, mode: str, title: str, body: str, action: str
    ) -> tuple[Gtk.Stack, Gtk.Button, Gtk.Box]:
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
        waiting = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        waiting.set_valign(Gtk.Align.CENTER)
        message = ("Waiting for the first run to finish. Completed runs and partial responses are kept if you stop."
                   if mode == "latency" else
                   "Waiting for the first model to finish. Each round sends three prompts; completed evidence is kept if you stop."
                   if mode == "fingerprints" else
                   "Waiting for the first check to finish. Completed checks and partial responses are kept if you stop.")
        heading = self._section_label("Waiting for the first result")
        explanation = self._caption(message)
        waiting.append(heading)
        waiting.append(explanation)
        self._waiting_copy[mode] = (heading, explanation)
        queue = Gtk.ListBox()
        queue.set_selection_mode(Gtk.SelectionMode.NONE)
        queue.update_property([Gtk.AccessibleProperty.LABEL], ["Selected models queue"])
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_propagate_natural_height(True)
        scroll.set_max_content_height(140)
        scroll.set_has_frame(True)
        scroll.set_child(queue)
        scroll.set_visible(False)
        label = self._caption("Model queue")
        label.set_wrap(True)
        disclosure = Gtk.Expander()
        disclosure.set_label_widget(label)
        disclosure.set_child(scroll)
        disclosure.set_visible(False)
        disclosure.update_property([Gtk.AccessibleProperty.LABEL], ["Model queue"])
        waiting.append(disclosure)
        self._queue_disclosures[mode] = disclosure
        self._waiting_queues[mode] = queue
        self._waiting_rows[mode] = {}
        self._waiting_states[mode] = {}
        self._waiting_scrolls[mode] = scroll
        self._waiting_boxes[mode] = waiting
        stack.add_named(waiting, "waiting")
        page.append(stack)
        return stack, button, waiting

    def _reset_waiting_queue(self, mode: str, models: list[str]) -> None:
        queue = self._waiting_queues[mode]
        child = queue.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            queue.remove(child)
            child = next_child
        self._waiting_rows[mode] = {}
        self._waiting_states[mode] = {}
        for model in models:
            row = Gtk.ListBoxRow()
            row.set_selectable(False)
            row.set_activatable(False)
            line = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
            name = Gtk.Label(label=model, xalign=0, hexpand=True)
            name.set_ellipsize(Pango.EllipsizeMode.END)
            name.set_width_chars(18)
            name.set_max_width_chars(32)
            name.set_tooltip_text(model)
            state = self._caption("")
            state.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            state.set_hexpand(True)
            state.set_max_width_chars(65)
            line.append(name)
            line.append(state)
            row.set_child(line)
            queue.append(row)
            self._waiting_rows[mode][model] = row
            self._update_waiting_model(mode, model, "Waiting")
        disclosure = self._queue_disclosures[mode]
        disclosure.get_label_widget().set_text("Model queue")
        disclosure.update_property([Gtk.AccessibleProperty.LABEL], ["Model queue"])
        disclosure.set_expanded(True)
        disclosure.set_visible(bool(models))
        self._waiting_scrolls[mode].set_visible(bool(models))

    def _update_waiting_model(self, mode: str, model: str | None, state: str) -> None:
        row = self._waiting_rows[mode].get(model)
        if row is None:
            return
        self._waiting_states[mode][model] = state
        row.get_child().get_last_child().set_text(state)
        row.update_property([Gtk.AccessibleProperty.LABEL], [f"{model}: {state}"])

    def _fingerprint_outcome(self, result: ModelDetection) -> tuple[str, bool]:
        round_errored = any(round_.error or round_.sample_errors for round_ in result.rounds)
        progress = f"{result.scored_rounds}/{result.requested_rounds} rounds produced a ranking."
        if result.cancelled:
            return f"Stopped · {progress} Detection stopped; completed rounds are retained.", round_errored
        errored = bool(result.error or round_errored)
        if errored:
            return f"Finished with errors · {progress} {result.error or 'Errors recorded; see results.'}", errored
        return f"Finished · {progress}", False

    def _finish_waiting_queue(self, mode: str, reason: str) -> None:
        latest_runs = {record.model: record for record in self._records} if mode == "latency" else {}
        detections = {result.model: result for result in self._detection_results} if mode == "fingerprints" else {}
        records_by_model = ({model: [record for record in self._records if record.model == model]
                             for model in self._waiting_states[mode]} if mode == "latency" else {})
        counts = {"Finished": 0, "Finished with errors": 0, "Stopped": 0, "Not run": 0}
        stopped_errors = 0
        for model, current in self._waiting_states[mode].items():
            started = current.startswith("Running")
            errored = False
            if mode == "reasoning":
                eligibility = dict(self._reasoning_eligibility)[model]
                attempts = [attempt for attempt in self._reasoning_attempts if attempt.model == model]
                errored = any(attempt.skip_reason or (attempt.result is not None and
                              attempt.result.status not in ("ok", "cancelled")) for attempt in attempts)
                sent = sum(attempt.result is not None for attempt in attempts)
                planned = 6 * len(self._reasoning_variants.get(model, ()))
                if eligibility.target is None:
                    state = f"Not run · {_reasoning_eligibility_text(eligibility.reason)}"
                elif len(attempts) == planned:
                    state = f"{'Finished with errors' if errored else 'Finished'} · {sent} of {planned} requests sent."
                elif attempts or started:
                    state = f"{'Finished with errors' if reason == 'error' else 'Stopped'} · {sent} of {planned} requests sent."
                else:
                    state = "Not run"
            elif mode == "fingerprints":
                result = detections.get(model)
                if result is None:
                    state = ("Finished with errors · No result returned; see status above."
                             if started and reason in ("error", "auth") else
                             "Stopped · No result returned; see status above." if started else "Not run")
                else:
                    state, errored = self._fingerprint_outcome(result)
            else:
                latest = latest_runs.get(model)
                if latest is None:
                    state = ("Finished with errors · No result returned; see status above."
                             if started and reason in ("error", "auth") else
                             "Stopped · No result returned; see status above." if started else "Not run")
                else:
                    failed = sum(record.result.status not in ("ok", "cancelled")
                                 for record in records_by_model[model])
                    errored = failed > 0
                    run_text = f"Finished run {latest.run_index} of {self._speed_runs}."
                    if latest.run_index == self._speed_runs and latest.result.status != "cancelled":
                        state = (f"Finished · {run_text}" if not failed else
                                 f"Finished with errors · {run_text} {_count_text(failed, 'run')} failed.")
                    elif reason in ("error", "auth") and failed:
                        state = f"Finished with errors · {run_text} {_count_text(failed, 'run')} failed."
                    else:
                        state = f"Stopped · {run_text}"
            self._update_waiting_model(mode, model, state)
            key = ("Finished with errors" if state.startswith("Finished with errors") else
                   "Finished" if state.startswith("Finished") else
                   "Stopped" if state.startswith("Stopped") else "Not run")
            counts[key] += 1
            if key == "Stopped" and errored:
                stopped_errors += 1
        parts = []
        for key in ("Finished", "Finished with errors", "Stopped", "Not run"):
            if counts[key]:
                part = f"{key}: {counts[key]}"
                if key == "Stopped" and stopped_errors:
                    part += f" ({stopped_errors} with errors)"
                parts.append(part)
        summary = "Queue history — " + " · ".join(parts)
        disclosure = self._queue_disclosures[mode]
        disclosure.get_label_widget().set_text(summary)
        disclosure.update_property([Gtk.AccessibleProperty.LABEL], [summary])
        disclosure.set_expanded(False)
        disclosure.set_visible(bool(self._waiting_rows[mode]))

    def _show_result_state(self, mode: str, has_results: bool, active: bool) -> None:
        stack = {"latency": self._results_content_stack, "fingerprints": self._fp_content_stack,
                 "reasoning": self._reasoning_content_stack}[mode]
        disclosure = self._queue_disclosures[mode]
        target = self._result_contents[mode] if has_results else self._waiting_boxes[mode]
        if disclosure.get_parent() is not target:
            disclosure.get_parent().remove(disclosure)
            if has_results:
                target.prepend(disclosure)
            else:
                target.append(disclosure)
        has_queue = bool(self._waiting_rows[mode])
        disclosure.set_visible(has_queue)
        heading, explanation = self._waiting_copy[mode]
        heading.set_text("Waiting for the first result" if active else "No results finished")
        if active:
            explanation.set_text(
                "Waiting for the first run to finish. Completed runs and partial responses are kept if you stop."
                if mode == "latency" else
                "Waiting for the first model to finish. Each round sends three prompts; completed evidence is kept if you stop."
                if mode == "fingerprints" else
                "Waiting for the first check to finish. Completed checks and partial responses are kept if you stop."
            )
        else:
            explanation.set_text("Open Queue history to review each model, or return to Setup to try again.")
        stack.set_visible_child_name("content" if has_results else "waiting" if active or has_queue else "empty")
        title = {"latency": "Speed", "fingerprints": "Fingerprint", "reasoning": "Reasoning"}[mode]
        self._stack.get_page(stack.get_parent()).set_title(title)

    def _result_context(self, page: Gtk.Box, mode: str) -> None:
        summary = self._caption("")
        summary.set_visible(False)
        settings = self._caption("")
        settings.set_selectable(True)
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_min_content_height(110)
        scroll.set_propagate_natural_height(True)
        scroll.set_max_content_height(220)
        scroll.set_child(settings)
        disclosure = Gtk.Expander(label="Original test settings")
        disclosure.set_child(scroll)
        disclosure.set_visible(False)
        page.append(summary)
        page.append(disclosure)
        self._provenance[mode] = (summary, disclosure, settings)
        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons = []
        tooltips = {
            "run": f"Runs current Setup, not the original test settings; review inputs before replacing results. ({self._shortcut_label('run-again', 'Ctrl+R')})",
            "models": f"Select models in Setup. ({self._shortcut_label('change-models', 'Ctrl+M')})",
            "setup": f"Return to Setup without starting a test. ({self._shortcut_label('back-to-setup', 'Alt+Left')})",
        }
        for label, action in (("Replace results and run", "run"), ("Change models", "models"), ("Back to Setup", "setup")):
            button = Gtk.Button(label=label)
            button.connect("clicked", lambda _, action=action: self._result_action(mode, action))
            button.set_tooltip_text(tooltips[action])
            if action == "run":
                button.add_css_class("destructive-action")
            elif action == "setup":
                button.add_css_class("suggested-action")
            actions.append(button)
            buttons.append(button)
        page.append(actions)
        secondary = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        copy = Gtk.Button(label="Copy results")
        copy.set_tooltip_text("Copy original settings and evidence; excludes prompts, generated text, metadata, and credentials."
                              f" ({self._shortcut_label('copy-results', 'Ctrl+Shift+C')})")
        copy.connect("clicked", lambda *_: self._copy_result_report(mode))
        secondary.append(copy)
        buttons.append(copy)
        feedback = self._caption("")
        feedback.set_visible(False)
        secondary.append(feedback)
        page.append(secondary)
        self._copy_feedback[mode] = feedback
        self._result_actions[mode] = tuple(buttons)

    def _capture_snapshot(self, mode: str, endpoint: str, models: list[str], settings: tuple[tuple[str, str | int | float | bool], ...]) -> None:
        profile = self._current_profile
        key = self._effective_key()
        keys = tuple(value for value in (key, self._report_keys.get(mode, "")) if value)

        def safe(text: str) -> str:
            for secret in keys:
                text = text.replace(secret, "[redacted]")
            return text

        snapshot = ResultSnapshot(profile.name if profile else "", _safe_endpoint(endpoint), tuple(models), settings,
                                  time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self._report_keys[mode] = key
        self._snapshots[mode] = snapshot
        protocol = next((str(value) for name, value in settings if name == "Protocol"), "")
        summary, disclosure, detail = self._provenance[mode]
        summary.set_text(safe("Original test: " + " · ".join(part for part in (snapshot.profile_name, snapshot.endpoint, protocol) if part)))
        summary.set_tooltip_text(summary.get_text())
        detail.set_text(safe("\n".join((f"Profile: {snapshot.profile_name}", f"Endpoint: {snapshot.endpoint}",
                                       "Models: " + ", ".join(snapshot.models),
                                       *(f"{name}: {_format_setting_value(value)}" for name, value in snapshot.settings)))))
        summary.set_visible(True)
        disclosure.set_visible(True)
        disclosure.set_expanded(False)

    def _result_report(self, mode: str) -> str:
        snapshot = self._snapshots[mode]
        if snapshot is None:
            return ""
        lines = [f"LLM Model Tester — {dict(TEST_OPTIONS)[mode]}", f"Session started: {snapshot.started_at or DASH}",
                 f"Profile: {snapshot.profile_name}", f"Endpoint: {_safe_endpoint(snapshot.endpoint)}",
                 "Models: " + ", ".join(snapshot.models), "", "Original test settings"]
        allowed = {"Protocol", "Runs per model", "Max tokens", "Stall timeout (s)", "Max duration (s)",
                   "Request token usage", "Rounds requested", "Per-response timeout (s)", "Samples per round",
                   "Parallel responses", "Update check", "Max output tokens", "Response timeout (s)",
                   "Parameter sweep", "Requests planned"}
        for name, value in snapshot.settings:
            if name in allowed:
                lines.append(f"{name}: {_format_setting_value(value)}")
        settings = dict(snapshot.settings)
        if "Prompt" in settings:
            lines.append("Prompt: one shared prompt (text excluded)")
        if "Prompt suite" in settings:
            lines.append(f"Prompt suite: {settings['Prompt suite']} · three fixed prompts (text excluded)")
        lines.extend(("", "Per-model evidence"))
        outcomes = self._waiting_states[mode]
        if mode == "latency":
            for summary in summarize(self._records, list(snapshot.models)):
                planned, failed, not_run = self._speed_run_counts(summary)
                lines.extend((summary.model, f"Successful runs: {summary.ok}/{planned} planned · Attempted: {summary.attempted} · Failed: {failed} · Not run: {not_run}",
                    f"Median first text: {_format_ms(summary.ttft_ms)} ms · Total: {_format_seconds(summary.total_ms)} s · Tokens/s: {_format_tps(summary.tps)}",
                    f"Median first byte: {_format_ms(summary.first_byte_ms)} ms · Stream-gap p95: {_format_ms(summary.gap_p95_ms)} ms · Completion tokens: {_format_tokens(summary.tokens)}"))
                for record in self._records:
                    if record.model != summary.model:
                        continue
                    result = record.result
                    lines.append(f"Run {record.run_index}: {_human_run_status(result.status)} · HTTP {result.http_status if result.http_status is not None else DASH} · First text: {_format_ms(result.ttft_ms)} ms · Total: {_format_seconds(result.total_ms)} s · Tokens/s: {_format_tps(result.tps)}")
                lines.append("Outcome: " + outcomes.get(summary.model, "No terminal outcome recorded").split(" · ")[0])
            caveat = "Client-observed responsiveness, not answer quality. Network/proxy buffering is included. Medians use successful runs; — means unavailable, not zero. Stream gaps are not individual token timings."
        elif mode == "fingerprints":
            detections = {result.model: result for result in self._detection_results}
            for model in snapshot.models:
                lines.append(model)
                result = detections.get(model)
                if result is None:
                    lines.append("Evidence: no result returned")
                else:
                    lines.append(f"Rounds scored: {result.scored_rounds}/{result.requested_rounds} · Evidence: {result.evidence_status}")
                    latest = result.latest_scored_round
                    candidate = latest.candidates[0] if latest and result.evidence_status != "No identified reply" else None
                    probability = result.calibrated_probability
                    lines.append(f"Latest candidate: {candidate.display_name if candidate else DASH} · Probability within library: {f'{probability:.1%}' if probability is not None else DASH}")
                    for round_ in result.rounds:
                        lines.append(f"Round {round_.index}: {round_.label} · Samples used: {round_.used_outputs}/{round_.sample_count} · Errors: {len(round_.sample_errors) + bool(round_.error)}")
                lines.append("Outcome: " + outcomes.get(model, "No terminal outcome recorded").split(" · ")[0])
            caveat = "Rankings and calibrated probabilities are relative to the fixed fingerprint library, not verified upstream identity or general accuracy. Probability requires three valid samples and a calibrated ranking. — means unavailable."
        else:
            summaries = {(item.model, item.variant_index): item for item in summarize_reasoning(self._reasoning_attempts, self._reasoning_variants)}
            for model in snapshot.models:
                lines.append(model)
                for index, pair in enumerate(self._reasoning_variants.get(model, ())):
                    summary = summaries[(model, index)]
                    lines.extend((self._reasoning_variant_name(pair, index),
                        f"Off acceptance: {summary.off_acceptance} · Off finding: {summary.off_status}",
                        f"On acceptance: {summary.on_acceptance} · On finding: {summary.on_status}",
                        f"{summary.attempted} of 6 requests sent · Checks resolved: {summary.resolved}/6"))
                if model not in self._reasoning_variants:
                    lines.append("No control evidence; model not run")
                lines.append("Outcome: " + outcomes.get(model, "No terminal outcome recorded").split(" · ")[0])
            caveat = "Catalog support is advisory. Accepted means HTTP 200, not that a control was honored; HTTP 400/422 rejection does not identify the responsible field. Missing/incomplete telemetry is Inconclusive, not zero. Reported reasoning cannot prove hidden internal state or effort amounts."
        lines.extend(("", "Evidence limitations", caveat,
                      "Session-only evidence. Full prompts, generated text, raw endpoint metadata, and credentials are excluded."))
        report = "\n".join(lines)
        for key in (self._report_keys.get(mode, ""), self._effective_key()):
            if key:
                report = report.replace(key, "[redacted]")
        return report

    def _copy_result_report(self, mode: str) -> None:
        if self._queue_active or self._replacement_pending or not self._has_results(mode):
            return
        report = self._result_report(mode)
        if not report:
            return
        try:
            self.get_clipboard().set(report)
        except (GLib.Error, RuntimeError, TypeError, ValueError):
            self._announce_status("Failed to copy result report.")
            self._set_copy_feedback(mode, "Failed to copy result report.")
        else:
            self._announce_status("Copied result report to clipboard.")
            self._set_copy_feedback(mode, "Copied report to clipboard.")

    def _set_copy_feedback(self, mode: str, message: str) -> None:
        label = self._copy_feedback.get(mode)
        if label is None:
            return
        source = self._copy_feedback_sources.get(mode, 0)
        if source:
            GLib.source_remove(source)
        label.set_text(message)
        label.set_visible(True)
        self._copy_feedback_sources[mode] = GLib.timeout_add(3000, self._clear_copy_feedback, mode)

    def _clear_copy_feedback(self, mode: str) -> bool:
        self._copy_feedback_sources.pop(mode, None)
        label = self._copy_feedback.get(mode)
        if label is not None:
            label.set_text("")
            label.set_visible(False)
        return GLib.SOURCE_REMOVE

    def _snapshot_protocol(self, mode: str) -> str:
        snapshot = self._snapshots.get(mode)
        if snapshot is None:
            return ""
        return next((str(value) for name, value in snapshot.settings if name == "Protocol"), "")

    def _responses_retry_hint(
        self, mode: str, *, statuses: set[int] | None = None, errors: list[str] | None = None
    ) -> str:
        if self._snapshot_protocol(mode) != "Responses":
            return ""
        bad_status = any(status in (400, 404) for status in (statuses or ()))
        bad_error = any("HTTP 400" in error or "HTTP 404" in error for error in (errors or ()))
        if not bad_status and not bad_error:
            return ""
        return (" If this endpoint does not support Responses, change Protocol to Chat Completions "
                "in Setup, then run current setup.")

    def _install_result_actions(self) -> None:
        application = self.get_application()
        for name, shortcut, action in (
            ("run-again", "<Control>r", "run"),
            ("change-models", "<Control>m", "models"),
            ("back-to-setup", "<Alt>Left", "setup"),
            ("copy-results", "<Control><Shift>c", "copy"),
        ):
            simple = Gio.SimpleAction.new(name, None)
            simple.connect("activate", lambda _action, _parameter, action=action: self._activate_result_shortcut(action))
            self.add_action(simple)
            self._result_action_actions[name] = simple
            if application is not None:
                application.set_accels_for_action(f"win.{name}", [shortcut])

    def _shortcut_label(self, action: str, fallback: str) -> str:
        application = self.get_application()
        if application is not None:
            for accelerator in application.get_accels_for_action(f"win.{action}"):
                parsed, key, modifiers = Gtk.accelerator_parse(accelerator)
                if parsed:
                    return Gtk.accelerator_get_label(key, modifiers)
        return fallback

    def _activate_result_shortcut(self, action: str) -> None:
        page = self._stack.get_visible_child_name()
        if page not in ("results", "fingerprints", "reasoning") or self._queue_active or self._replacement_pending:
            return
        mode = {"results": "latency", "fingerprints": "fingerprints", "reasoning": "reasoning"}[page]
        buttons = self._result_actions.get(mode)
        if not buttons:
            return
        if action == "copy":
            if buttons[-1].get_sensitive():
                self._copy_result_report(mode)
            return
        index = {"run": 0, "models": 1, "setup": 2}[action]
        if not buttons[index].get_sensitive():
            return
        self._result_action(mode, action)

    def _result_action(self, mode: str, action: str) -> None:
        if self._queue_active or self._replacement_pending:
            return
        self._setup_workflow(mode)
        if action == "run":
            self._on_start(self._result_actions[mode][0])
        elif action == "models":
            self._focus_models()
            if not self._model_rows:
                self._on_fetch(self._fetch_button)

    def _focus_models(self) -> None:
        target = next((box for row, box in zip(self._model_rows, self._model_checkboxes) if row.get_visible()),
                      self._search if self._model_rows else self._fetch_button)
        target.grab_focus()
        GLib.idle_add(self._ensure_models_visible)
        if self._setup_scroller.get_mapped():
            GLib.timeout_add(50, self._ensure_models_visible)

    def _reveal_models(self) -> bool:
        if not self._fetch_focus_hint:
            return GLib.SOURCE_REMOVE
        if self._model_checkboxes:
            self._model_checkboxes[0].grab_focus()
        else:
            self._fetch_button.grab_focus()
        GLib.idle_add(self._ensure_fetched_models_visible)
        if self._setup_scroller.get_mapped():
            GLib.timeout_add(50, self._ensure_fetched_models_visible)
        return GLib.SOURCE_REMOVE

    def _on_first_model_mapped(self, *_args: Any) -> None:
        if not self._first_model_mapped:
            self._first_model_mapped = True
            if self._fetch_focus_hint and self._model_checkboxes:
                self._model_checkboxes[0].grab_focus()
                self._watch_models_adjustment()
                GLib.idle_add(self._ensure_fetched_models_visible)

    def _watch_models_adjustment(self) -> None:
        if not self._models_adjust_handler:
            self._models_adjust_handler = self._setup_scroller.get_vadjustment().connect(
                "changed", self._on_models_adjustment_changed
            )

    def _on_models_adjustment_changed(self, _adjustment: Gtk.Adjustment) -> None:
        GLib.idle_add(self._ensure_fetched_models_visible)

    def _ensure_fetched_models_visible(self) -> bool:
        if self._fetch_focus_hint:
            self._ensure_models_visible()
        return GLib.SOURCE_REMOVE

    def _stop_watching_models_adjustment(self) -> None:
        if self._models_adjust_handler:
            self._setup_scroller.get_vadjustment().disconnect(self._models_adjust_handler)
            self._models_adjust_handler = 0

    def _ensure_models_visible(self) -> bool:
        if self._fetch_focus_hint and self._model_checkboxes and not self._model_checkboxes[0].has_focus():
            self._model_checkboxes[0].grab_focus()
        found, bounds = self._models_section.compute_bounds(self._setup_scroller)
        if not found:
            return GLib.SOURCE_REMOVE
        adjustment = self._setup_scroller.get_vadjustment()
        viewport = adjustment.get_page_size()
        if viewport <= 0:
            return GLib.SOURCE_REMOVE
        first = next((row for row in self._model_rows if row.get_visible()), None)
        first_found, first_bounds = first.compute_bounds(self._setup_scroller) if first else (False, None)
        if (not self._connection_expander.get_expanded() and bounds.get_y() >= 0 and first_found
                and first_bounds.get_y() >= 0 and first_bounds.get_y() + first_bounds.get_height() <= viewport):
            self._stop_watching_models_adjustment()
            return GLib.SOURCE_REMOVE
        desired = adjustment.get_value() + bounds.get_y() - 8
        target = max(adjustment.get_lower(), min(adjustment.get_upper() - viewport, desired))
        if abs(target - adjustment.get_value()) > 0.5:
            adjustment.set_value(target)
        self._stop_watching_models_adjustment()
        return GLib.SOURCE_REMOVE

    def _install_selection_contrast(self) -> None:
        self._window_css_class = f"app-window-{id(self)}"
        self.add_css_class(self._window_css_class)
        self._selection_provider = Gtk.CssProvider()
        self._selection_class = f"result-selection-{id(self)}"
        for listbox in (self._fp_list, self._results_list, self._reasoning_list, self._reasoning_variant_list):
            listbox.add_css_class(self._selection_class)
        self._selection_display = self.get_display()
        self._theme_settings = Gtk.Settings.get_default()
        if self._theme_settings is None or self._selection_display is None:
            return
        Gtk.StyleContext.add_provider_for_display(self._selection_display, self._selection_provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        signals = ["notify::gtk-theme-name"]
        if self._theme_settings.find_property("gtk-interface-color-scheme") is not None:
            signals.append("notify::gtk-interface-color-scheme")
        elif self._theme_settings.find_property("gtk-application-prefer-dark-theme") is not None:
            signals.append("notify::gtk-application-prefer-dark-theme")
        self._theme_handlers = [self._theme_settings.connect(signal, self._refresh_selection_contrast)
                                for signal in signals]
        self._refresh_selection_contrast()
        self.connect("destroy", self._cleanup_selection_contrast)

    def _active_theme_name(self) -> str:
        override = os.environ.get("GTK_THEME", "").split(":", 1)[0].strip()
        if override:
            return override
        settings = getattr(self, "_theme_settings", None)
        return settings.get_property("gtk-theme-name") if settings is not None else ""

    def _theme_color(self, name: str) -> tuple[float, float, float] | None:
        # Named-color lookup is deprecated in GTK4, but keeps this repair theme-owned.
        found, color = self._fp_list.get_style_context().lookup_color(name)
        return (color.red, color.green, color.blue) if found and color.alpha == 1 else None

    def _refresh_selection_contrast(self, *_: Any) -> None:
        background = self._theme_color("theme_selected_bg_color")
        foreground = self._theme_color("theme_selected_fg_color")
        candidates = tuple(color for name in ("theme_text_color", "theme_base_color")
                           if (color := self._theme_color(name)) is not None)
        chosen = _selection_foreground(background, foreground, candidates) if background is not None and foreground is not None else None
        parts = [COMPACT_TABS_CSS]
        if chosen is not None:
            red, green, blue = (round(value * 255) for value in chosen)
            parts.append(f".{self._selection_class} row:selected label {{ color: rgb({red}, {green}, {blue}); }}")
        if self._active_theme_name() in ("Breeze", "Breeze-Dark"):
            parts.append(f".{self._window_css_class} scrollbar.vertical slider {{ min-width: 8px; }}")
            parts.append(f".{self._window_css_class} scrollbar.horizontal slider {{ min-height: 8px; }}")
        self._selection_provider.load_from_string("\n".join(parts))

    def _cleanup_selection_contrast(self, *_: Any) -> None:
        for source in self._copy_feedback_sources.values():
            if source:
                GLib.source_remove(source)
        self._copy_feedback_sources.clear()
        if getattr(self, "_theme_settings", None) is not None:
            for handler in self._theme_handlers:
                self._theme_settings.disconnect(handler)
            self._theme_handlers = []
        if getattr(self, "_selection_display", None) is not None:
            Gtk.StyleContext.remove_provider_for_display(self._selection_display, self._selection_provider)

    def _result_panes(
        self, mode: str, content: Gtk.Box, header: Gtk.Grid, results_scroll: Gtk.ScrolledWindow,
        detail: Gtk.Widget, interpretation: Gtk.Widget | None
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
        if interpretation is not None:
            interpretation.set_focusable(True)
            lower.append(interpretation)
        lower.append(detail)
        paned = Gtk.Paned(orientation=Gtk.Orientation.VERTICAL, vexpand=True)
        paned.header_widget = header
        paned.header_scroll = header_scroll
        paned.results_scroll = results_scroll
        paned.set_shrink_start_child(False)
        paned.set_shrink_end_child(True)
        paned.set_resize_start_child(True)
        paned.set_resize_end_child(True)
        paned.set_start_child(upper)
        paned.set_end_child(lower)
        content.append(paned)
        self._result_panes_by_mode[mode] = paned
        results_scroll.get_vadjustment().connect("changed", lambda *_: self._fit_result_panes(mode))

    def _fit_result_panes(self, mode: str) -> None:
        paned = self._result_panes_by_mode.get(mode)
        if paned is None:
            return
        rows = {"latency": self._result_rows, "fingerprints": self._detection_rows,
                "reasoning": self._reasoning_model_rows}[mode]
        measured_rows = tuple(islice(rows.values(), 4))
        widgets = (paned.header_widget, *measured_rows)
        width = max(paned.get_width(), *(widget.measure(Gtk.Orientation.HORIZONTAL, -1)[0] for widget in widgets))
        header_height = paned.header_widget.measure(Gtk.Orientation.VERTICAL, width)[1]
        row_heights = [row.measure(Gtk.Orientation.VERTICAL, width)[1] for row in measured_rows]
        compact = mode == "reasoning" and (self.get_height() or self.get_default_size()[1]) <= COMPACT_RESULT_HEIGHT
        lower_minimum = 0 if compact else 64
        if mode == "reasoning":
            self._reasoning_reading_scroll.set_min_content_height(lower_minimum)
        table_minimum = sum(row_heights if compact else row_heights[:2]) + (8 if row_heights else 0)
        minimum = header_height + table_minimum
        for scroller, height in ((paned.header_scroll, header_height), (paned.results_scroll, table_minimum)):
            if scroller.get_min_content_height() != height:
                scroller.set_min_content_height(height)
        position = header_height + sum(row_heights) + (8 if row_heights else 0)
        if paned.get_height() > 0:
            position = max(minimum, min(position, paned.get_height() - lower_minimum))
        if paned.get_position() != position:
            paned.set_position(position)

    def _setup_workflow(self, mode: str) -> None:
        if self._queue_active or self._replacement_pending:
            return
        self._test_type.set_selected(next(i for i, (value, _) in enumerate(TEST_OPTIONS) if value == mode))
        self._stack.set_visible_child_name("setup")
        self._setup_scroller.get_vadjustment().set_value(0)
        self._focus_requirement()

    def _announce_status(self, message: str) -> None:
        if hasattr(self, "announce"):
            self.announce(message, Gtk.AccessibleAnnouncementPriority.MEDIUM)

    def _evidence_label(self, result: ModelDetection) -> str:
        latest = result.latest_scored_round
        if result.evidence_status == "Complete ranking" and latest is not None:
            return f"Round {latest.index} complete"
        return result.evidence_status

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
                f"{result.scored_rounds} of {result.requested_rounds}",
                latest.candidates[0].display_name if latest else DASH,
                self._evidence_label(result),
                f"{result.calibrated_probability:.0%}" if result.calibrated_probability is not None else DASH,
            )
            for column, (value, width) in enumerate(zip(values, FINGERPRINT_COLUMN_WIDTHS)):
                label = Gtk.Label(label=value, xalign=0 if column == 0 else 1)
                if width:
                    label.set_width_chars(width)
                if column == 1:
                    label.set_tooltip_text(f"{result.scored_rounds} of {_count_text(result.requested_rounds, 'requested round')} produced a ranking.")
                elif column == 4:
                    label.set_tooltip_text("Probability within the fingerprint library." if result.calibrated_probability is not None else "Unavailable: requires three valid samples and a calibrated ranking with a valid probability.")
                elif value == DASH:
                    label.set_tooltip_text("No round produced a candidate ranking.")
                if column == 3:
                    label.set_wrap(True)
                    label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
                    label.set_max_width_chars(width)
                if column in (0, 2):
                    label.set_ellipsize(Pango.EllipsizeMode.END)
                    label.set_max_width_chars(width or 16)
                    if column == 0:
                        label.set_width_chars(FINGERPRINT_COLUMN_WIDTHS[0])
                    label.set_tooltip_text(value if value != DASH else "No round produced a candidate ranking.")
                label.set_hexpand(column == 0)
                grid.attach(label, column, 0, 1, 1)
            row.set_child(grid)
            row.update_property([Gtk.AccessibleProperty.LABEL], [f"Model: {result.model}; Rounds: {result.scored_rounds} of {result.requested_rounds} produced a ranking; Latest candidate: {values[2]}; Evidence status: {self._evidence_label(result)}; Probability within the fingerprint library: {values[4] if values[4] != DASH else 'unavailable'}"])
            self._detection_rows[result.model] = row
            self._fp_list.append(row)
        active = self._queue_active and self._test_type_value() == "fingerprints"
        self._show_result_state("fingerprints", bool(self._detection_rows), active)
        if not self._detection_rows:
            self._selected_detection_model = None
            self._fp_finding_box.set_visible(False)
            self._fp_detail_buffer.set_text("")
            self._fp_interpretation.set_text("")
            self._fp_failures.set_text("")
            self._fp_failures.set_visible(False)
            self._fit_result_panes("fingerprints")
            return
        target = self._detection_rows.get(previous) if previous else None
        self._fp_list.select_row(target or next(iter(self._detection_rows.values())))
        self._fit_result_panes("fingerprints")

    def _on_detection_selected(
        self, _list_box: Gtk.ListBox, row: Gtk.ListBoxRow | None
    ) -> None:
        if row is None:
            self._fp_finding_box.set_visible(False)
            self._fp_interpretation.set_text("")
            self._fp_failures.set_text("")
            self._fp_failures.set_visible(False)
            return
        self._selected_detection_model = row.model_name
        result = next(item for item in self._detection_results if item.model == row.model_name)
        latest = result.latest_scored_round
        finding = ("No usable identity evidence" if result.evidence_status == "No identified reply" else
                   "No candidate ranking" if latest is None else f"Top library candidate: {latest.candidates[0].display_name}")
        self._fp_finding_heading.set_text(f"{result.model} — {finding}")
        probability = result.calibrated_probability
        self._fp_finding_probability.set_text("Probability within the fingerprint library: " +
            (f"{probability:.0%}" if probability is not None else "Unavailable"))
        self._fp_finding_box.set_visible(True)
        self._fp_interpretation.set_text(self._detection_interpretation(result))
        lines = [f"Model: {result.model}", f"Fingerprint library: {result.bank_models if result.bank_models is not None else DASH} models."]
        failures = []
        if result.error:
            failures.append(f"Error: {result.error}")
        if result.cancelled:
            failures.append("Detection was stopped; completed rounds are retained.")
        for round_result in result.rounds:
            lines.extend((
                "",
                f"Round {round_result.index}: {round_result.label} "
                f"({round_result.used_outputs}/{round_result.sample_count} valid samples)",
                round_result.reason,
            ))
            for rank, candidate in enumerate(round_result.candidates, 1):
                value = f"score {candidate.score:.3f}"
                if candidate.probability is not None:
                    value += f"; raw probability {candidate.probability:.1%}"
                lines.append(
                    f"{rank}. {candidate.display_name} ({candidate.family_name}) — {value}"
                )
            if round_result.error:
                failures.append(f"Round {round_result.index}: {round_result.error}")
            for index, error in round_result.sample_errors:
                failures.append(f"Round {round_result.index}, sample {index}: {error}")
        if not result.rounds:
            lines.append("No rounds were returned.")
        self._fp_detail_buffer.set_text("\n".join(lines))
        self._fp_failures.set_text("\n".join(failures))
        self._fp_failures.set_visible(bool(failures))

    def _detection_interpretation(self, result: ModelDetection) -> str:
        latest = result.latest_scored_round
        status = self._evidence_label(result)
        if latest is None:
            message = f"Evidence status: {status}. No round produced a candidate ranking."
        else:
            if result.calibrated_probability is not None:
                message = f"Evidence status: {status}. This compares only models represented in that library, not all possible models."
            elif status == "Partial ranking":
                message = (
                    f"Only {latest.used_outputs} of {latest.sample_count} "
                    f"samples {'was' if latest.used_outputs == 1 else 'were'} valid in that round. Evidence status: {status}. "
                    "A probability is unavailable because the evidence is incomplete. "
                    "Review sample errors before deciding whether to run current setup."
                )
            elif status == "No identified reply":
                message = (
                    f"Evidence status: {status}. The detector flagged the latest scored replies as not looking like normal "
                    "language-model replies. Do not treat its candidate ranking as identity evidence."
                )
            else:
                message = (
                    f"Evidence status: {status}. A probability is unavailable. "
                    "Treat this as a lead relative to the fingerprint library; it is not a complete probability ranking."
                )
            if result.scored_rounds < result.requested_rounds:
                message += (f" {result.scored_rounds} of {_count_text(result.requested_rounds, 'requested round')} "
                            f"produced a ranking; this evidence comes from round {latest.index}.")
        message += " Candidate within the fingerprint library, not a verified model identity."
        if result.cancelled:
            message += " Detection was stopped; completed evidence is retained."
        errors = [error for error in (result.error,) if error]
        for round_ in result.rounds:
            if round_.error:
                errors.append(round_.error)
            errors.extend(error for _, error in round_.sample_errors)
        if errors:
            message += (
                " Some detection work failed. Check the connection, key and timeout, then review "
                "the errors below before retrying."
            )
        hint = self._responses_retry_hint("fingerprints", errors=errors)
        if hint:
            message += hint
        return message

    def _set_detection_status(self) -> None:
        if self._detection_started is None:
            return
        elapsed = int(time.monotonic() - self._detection_started)
        queue = (f"{self._detection_completed} of {_count_text(self._detection_total, 'model')} finished"
                 if self._detection_total else "")
        parts = (queue, self._detection_target, f"{elapsed}s", self._detection_activity)
        self._fp_status.set_text(" · ".join(part for part in parts if part))

    def _detection_tick(self) -> bool:
        if self._fingerprint_session is not None:
            self._set_detection_status()
        return GLib.SOURCE_CONTINUE

    def _handle_detection_progress(self, progress: DetectionProgress) -> None:
        if progress.kind != "model_progress":
            self._detection_completed = progress.completed
        self._fp_progress.set_fraction(
            self._detection_completed / progress.total if progress.total else 0.0
        )
        self._fp_progress.set_text(f"{self._detection_completed} of {_count_text(progress.total, 'model')}")
        if progress.kind == "model_started":
            self._detection_target = progress.model or ""
            self._detection_activity = f"detecting {_count_text(progress.rounds, 'round')}"
            self._update_waiting_model("fingerprints", progress.model, f"Running · {self._detection_activity}")
            self._set_detection_status()
        elif progress.kind == "model_progress":
            self._detection_activity = progress.message
            self._update_waiting_model("fingerprints", progress.model, f"Running · {progress.message}")
            self._set_detection_status()
        elif progress.kind == "model_finished":
            result = progress.result
            if result is not None:
                self._detection_results.append(result)
                self._rebuild_fingerprints()
                detail = f"{result.scored_rounds}/{_count_text(result.requested_rounds, 'round')} produced a ranking."
                if result.error or result.cancelled:
                    detail += " " + (result.error or "Stopped.")
                self._detection_target = result.model
                self._detection_activity = detail
                outcome, _ = self._fingerprint_outcome(result)
                self._update_waiting_model("fingerprints", result.model, outcome)
                self._set_detection_status()
        elif progress.kind == "queue_done":
            self._queue_active = False
            self._fingerprint_session = None
            self._finish_waiting_queue("fingerprints", progress.reason)
            self._update_controls()
            if progress.reason == "auth":
                self._expand_connection()
                message = AUTH_MESSAGE
            elif progress.reason == "stopped":
                message = "Stopped. Completed evidence is retained below."
            elif progress.reason == "error":
                message = f"Detection failed: {progress.message}. Check the connection, key and timeout; completed evidence is retained below."
            else:
                message = f"Finished: {_count_text(progress.completed, 'model')}."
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
        if not self._connection_expander.get_expanded():
            return
        focus = self.get_focus()
        while focus is not None:
            if focus in (self._name_entry, self._base_entry, self._key_entry):
                break
            if focus is self._connection_expander:
                return
            focus = focus.get_parent()
        self._commit_current_profile()

    def _test_type_value(self) -> str:
        return TEST_OPTIONS[self._test_type.get_selected()][0]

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
            reasoning_max_tokens=self._reasoning_max_tokens_spin.get_value_as_int(),
            reasoning_timeout_s=self._reasoning_timeout_spin.get_value_as_int(),
            reasoning_sweep=self._reasoning_sweep_check.get_active(),
            reasoning_overrides=tuple(item for item in self._reasoning_overrides
                                      if item.profile_id in {profile.id for profile in self._profiles}),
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
        config = self._current_config()
        try:
            save_config(config)
        except OSError as exc:
            self._set_connection_status(f"Could not save settings: {exc}")
            return False
        self._last_config = config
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
        self._reasoning_overrides = config.reasoning_overrides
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
            self._restored_note = (
                "Last configuration restored; the saved profile no longer exists."
                if config.profile_id else ""
            )
        else:
            self._restored_note = "Last configuration restored."
        self._refresh_profile_caption()
        self._current_profile_index = self._repopulate_profiles(selected.id)
        self._load_profile_fields(selected)
        self._test_type.set_selected(next(i for i, (value, _) in enumerate(TEST_OPTIONS) if value == config.test_type))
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
        self._reasoning_max_tokens_spin.set_value(config.reasoning_max_tokens)
        self._reasoning_timeout_spin.set_value(config.reasoning_timeout_s)
        self._reasoning_sweep_check.set_active(config.reasoning_sweep)
        self._set_connection_status("\n".join(messages))
        self._show_key_status()

        self._restoring_config = False
        threading.Thread(target=self._load_keys_worker, daemon=True).start()

    def _profile_display_names(self) -> list[str]:
        groups: dict[str, list[str]] = {}
        for profile in self._profiles:
            groups.setdefault(profile.name, []).append(_safe_endpoint(profile.base_url))
        ordinals: dict[tuple[str, str], int] = {}
        names = []
        for profile in self._profiles:
            label = profile.name
            endpoints = groups[profile.name]
            if len(endpoints) > 1:
                safe = _safe_endpoint(profile.base_url)
                endpoint = urllib.parse.urlsplit(safe)
                label += f" — {endpoint.netloc}{endpoint.path}"
                if endpoints.count(safe) > 1:
                    key = (profile.name, safe)
                    ordinals[key] = ordinals.get(key, 0) + 1
                    label += f" ({ordinals[key]})"
            names.append(label)
        return names

    def _repopulate_profiles(self, select_id: str | None) -> int:
        names = self._profile_display_names()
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
        if self._profiles:
            profile = self._profiles[index]
            self._profile_dropdown.set_tooltip_text(f"{profile.name}\n{_safe_endpoint(profile.base_url)}")
        else:
            self._profile_dropdown.set_tooltip_text(None)
        return index

    def _load_profile_fields(self, profile: Profile | None) -> None:
        self._fetch_focus_hint = False
        self._stop_watching_models_adjustment()
        self._loading_profile_fields = True
        try:
            if profile is None:
                self._name_entry.set_text("")
                self._base_entry.set_text("")
            else:
                self._name_entry.set_text(profile.name)
                self._base_entry.set_text(profile.base_url)
            self._protocol_dropdown.set_selected(
                self._protocol_index(
                    profile.protocol if profile is not None else CHAT_COMPLETIONS
                )
            )
            self._sync_usage_availability()
        finally:
            self._loading_profile_fields = False
        self._key_entry.set_text("")
        self._set_connection_status("")
        self._profile_dropdown.set_tooltip_text(f"{profile.name}\n{_safe_endpoint(profile.base_url)}" if profile else None)
        self._show_key_status()
        self._update_controls()
        self._sync_connection_readiness(restoring=True)

    def _set_connection_status(self, text: str) -> None:
        self._connection_status.set_text(text)
        self._connection_status.set_visible(bool(text))
        if text:
            self._expand_connection()

    def _sync_connection_readiness(self, *, restoring: bool = False) -> None:
        needs_connection = (
            bool(validate_base_url(self._base_entry.get_text().strip()))
            or bool(self._connection_status.get_text())
            or (self._keys_loaded and self._test_type_value() == "fingerprints" and not self._effective_key())
        )
        if needs_connection:
            self._expand_connection()
        elif restoring:
            self._connection_expander.set_expanded(False)

    def _expand_connection(self) -> None:
        self._fetch_focus_hint = False
        self._stop_watching_models_adjustment()
        self._connection_expander.set_expanded(True)

    def _on_connection_expanded(self, *_: Any) -> None:
        if self._connection_expander.get_expanded():
            self._fetch_focus_hint = False
            self._stop_watching_models_adjustment()
        self._refresh_connection_summary()

    def _on_connection_field_changed(self, entry: Gtk.Widget) -> None:
        if entry is self._base_entry and not self._loading_profile_fields:
            self._expand_connection()
        self._show_key_status()
        if not self._loading_profile_fields:
            self._sync_connection_readiness()

    def _refresh_connection_summary(self) -> None:
        key = self._effective_key()
        parts = [_safe_endpoint(self._base_entry.get_text()), self._protocol_label()]
        if not self._connection_expander.get_expanded():
            parts.append(self._key_status.get_text())
        text = " · ".join(parts)
        if key:
            text = text.replace(key, "[redacted]")
        self._connection_summary.set_text(text)
        self._connection_summary.set_tooltip_text(text)
        self._connection_summary.update_property([Gtk.AccessibleProperty.DESCRIPTION], [text])
        self._connection_expander.update_property([Gtk.AccessibleProperty.DESCRIPTION], [text])

    def _refresh_profile_caption(self) -> None:
        text = "Settings save automatically and are restored at startup; results last only until you close the app."
        if self._restored_note:
            text += " " + self._restored_note
        self._profile_caption.set_text(text)

    def _show_key_status(self) -> None:
        if self._key_warning:
            status = "Keyring unavailable; keys are kept for this session only."
        else:
            profile = self._current_profile
            status = "Key stored securely." if profile is not None and self._keys.get(profile.id) else "No stored key."
        if self._test_type_value() == "fingerprints" and not self._effective_key():
            status += " Required for fingerprint detection."
        self._key_status.set_text(status)
        self._refresh_connection_summary()

    def _sync_dropdown_name(self) -> None:
        model = self._profile_dropdown.get_model()
        if model is None:
            return
        names = self._profile_display_names()
        if names != [model.get_string(index) for index in range(model.get_n_items())]:
            selected = self._profile_dropdown.get_selected()
            self._updating_profiles = True
            try:
                model.splice(0, model.get_n_items(), names)
                self._profile_dropdown.set_selected(selected)
            finally:
                self._updating_profiles = False
        profile = self._current_profile
        if profile is not None:
            self._profile_dropdown.set_tooltip_text(f"{profile.name}\n{_safe_endpoint(profile.base_url)}")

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
        profile.protocol = self._protocol_value()
        self._sync_dropdown_name()

        try:
            save_profiles(self._profiles)
        except OSError as exc:
            self._set_connection_status(f"Could not save profile: {exc}")
            return False
        self._set_connection_status("")
        if self._restored_note:
            self._restored_note = ""
            self._refresh_profile_caption()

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
            self._set_connection_status(f"Could not save profile: {exc}")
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
            self._set_connection_status(f"Could not save profile: {exc}")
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
            self._set_connection_status(fallback_error)

    def _on_forget_key(self, _button: Gtk.Button) -> None:
        profile = self._current_profile
        if profile is None:
            return
        self._keys.pop(profile.id, None)
        self._key_entry.set_text("")
        self._key_mutations.clear(profile.id)
        self._show_key_status()
        self._sync_connection_readiness()
        self._update_controls()

    def _on_fetch(self, _button: Gtk.Button) -> None:
        if self._queue_active or self._replacement_pending or self._fetching:
            return
        if not self._commit_current_profile():
            return
        base_url = self._base_entry.get_text().strip()
        error = validate_base_url(base_url)
        if error:
            self._set_connection_status(error)
            self._base_entry.grab_focus()
            return
        if self._fetching or self._queue_active:
            return
        self._fetching = True
        self._fetch_generation += 1
        self._fetch_button.set_label("Fetching…")
        self._models_status.set_text("")
        self._update_controls()
        threading.Thread(
            target=self._fetch_worker,
            args=(base_url.rstrip("/"), self._effective_key(), self._discovery_scope(), self._fetch_generation),
            daemon=True,
        ).start()

    def _fetch_worker(self, base_url: str, api_key: str, scope: tuple[str, str, str], generation: int) -> None:
        try:
            with httpx.Client(trust_env=True, follow_redirects=False) as client:
                models = fetch_models(client, base_url, api_key)
        except Exception as exc:
            self._events.put(("models_error", (generation, scope, _error_text(exc))))
        else:
            self._events.put(("models_ok", (generation, scope, models)))

    def _cancel_fetch(self, _button: Gtk.Button) -> None:
        if not self._fetching:
            return
        self._fetch_generation += 1
        self._fetching = False
        self._fetch_focus_hint = False
        self._stop_watching_models_adjustment()
        self._fetch_button.set_label("Fetch models")
        message = "Model fetch cancelled. Existing models are unchanged."
        self._models_status.set_text(message)
        self._announce_status(message)
        self._update_controls()
        self._fetch_button.grab_focus()

    def _rebuild_models(self, models: list[str]) -> None:
        self._stop_watching_models_adjustment()
        child = self._models_list.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            self._models_list.remove(child)
            child = next_child
        self._model_rows = []
        self._models_list.append(self._models_placeholder)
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
                line = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
                line.set_margin_end(10)
                line.append(checkbox)
                annotation = self._caption("")
                annotation.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
                annotation.set_max_width_chars(32)
                button = Gtk.Button(label="Controls…")
                button.connect("clicked", lambda _, model=model: self._open_capability(model))
                line.append(annotation)
                line.append(button)
                row.reasoning_annotation = annotation
                row.capability_button = button
                row.set_child(line)
                self._models_list.append(row)
                self._model_rows.append(row)
                self._model_checkboxes.append(checkbox)
                if len(self._model_rows) == 1:
                    self._first_model_mapped = False
                    row.connect("map", self._on_first_model_mapped)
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
        if self._search.get_text().casefold().strip() != self._model_filter_term:
            self._clear_fetch_focus_hint()
        self._apply_model_filter()

    def _apply_model_filter(self) -> None:
        term = self._search.get_text().casefold().strip()
        self._model_filter_term = term
        for row in self._model_rows:
            row.set_visible(term in row.model_name.casefold())
        visible = any(row.get_visible() for row in self._model_rows)
        if not self._models_fetched:
            text = "No models loaded yet. Fetch models to begin."
        elif not self._model_rows:
            text = "No models are available to select. Check the message above, then fetch again."
        else:
            text = "No models match this filter. Clear the filter to see all models."
        self._models_placeholder.get_child().set_text(text)
        self._models_placeholder.set_visible(not visible)
        self._update_model_count()

    def _on_model_toggled(self, _checkbox: Gtk.CheckButton) -> None:
        if not self._restoring_models:
            self._clear_fetch_focus_hint()
        self._update_model_count()
        self._update_controls()
        if not self._restoring_models:
            self._schedule_config_save()

    def _update_model_count(self) -> None:
        if not self._models_fetched:
            self._models_count.set_text("")
            return
        shown = sum(row.get_visible() for row in self._model_rows)
        self._models_count.set_text(f"{shown} shown")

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
            return "Select at least one model in Models." if self._model_rows else "Fetch models, then select at least one."
        if self._test_type_value() == "fingerprints":
            if not self._effective_key():
                return "Enter an API key for fingerprint detection."
            return detector_problem()
        if self._test_type_value() == "reasoning":
            if self._models_scope != self._discovery_scope():
                return "Fetch models for this endpoint and protocol before checking reasoning"
            if not any(value.target is not None for _, value in self._editable_reasoning(self._checked_models())):
                return "Correct or reset the highlighted reasoning controls before starting."
            return None
        buffer = self._prompt_view.get_buffer()
        if not buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True).strip():
            return "Enter a prompt."
        return None

    def _focus_requirement(self) -> None:
        requirement = self._start_requirement()
        if validate_base_url(self._base_entry.get_text()):
            target = self._base_entry
            self._set_connection_status(requirement or "")
        elif self._test_type_value() == "fingerprints" and not self._effective_key() and self._checked_models():
            target = self._key_entry
        elif not self._checked_models():
            self._models_status.set_text(requirement or "")
            self._focus_models()
            return
        elif requirement and self._test_type_value() == "latency":
            target = self._prompt_view
        else:
            target = self._start_button
        if target in (self._base_entry, self._key_entry):
            self._expand_connection()
        target.grab_focus()

    def _current_test_settings(self, mode: str) -> tuple[tuple[str, str | int | float | bool], ...]:
        protocol = self._protocol_value()
        if mode == "latency":
            return (("Protocol", self._protocol_label()), ("Prompt", self._view_text(self._prompt_view).strip()),
                    ("Runs per model", self._runs_spin.get_value_as_int()), ("Max tokens", self._max_tokens_spin.get_value_as_int()),
                    ("Stall timeout (s)", float(self._stall_spin.get_value())), ("Max duration (s)", float(self._duration_spin.get_value())),
                    ("Request token usage", True if protocol == RESPONSES else self._usage_check.get_active()))
        if mode == "fingerprints":
            return (("Protocol", self._protocol_label()), ("Rounds requested", self._rounds_spin.get_value_as_int()),
                    ("Per-response timeout (s)", self._detection_timeout_spin.get_value_as_int()),
                    ("Samples per round", 3), ("Parallel responses", 1), ("Update check", False))
        eligibility = self._editable_reasoning(self._checked_models())
        targets = tuple(value.target for _, value in eligibility if value.target is not None)
        variants = {target.model: reasoning_variants(target, protocol=protocol,
                    sweep=self._reasoning_sweep_check.get_active()) for target in targets}
        settings = [("Protocol", self._protocol_label()), ("Prompt suite", PROMPT_SUITE), ("Prompts", "\n\n".join(PROMPTS)),
                    ("Max output tokens", self._reasoning_max_tokens_spin.get_value_as_int()),
                    ("Response timeout (s)", float(self._reasoning_timeout_spin.get_value())),
                    ("Parameter sweep", self._reasoning_sweep_check.get_active()),
                    ("Requests planned", sum(len(pairs) * len(PROMPTS) * 2 for pairs in variants.values())),
                    ("Testable models", ", ".join(target.model for target in targets))]
        for model, value in eligibility:
            if value.target:
                target = value.target
                settings.extend((
                    (f"{model} Catalog revision", target.catalog_revision),
                    (f"{model} Catalog ID", target.canonical_id or "No exact match"),
                    (f"{model} Catalog support", target.support),
                    (f"{model} Starting control", target.control_origin),
                    (f"{model} Conditions", target.conditions),
                    (f"{model} Sources", "\n".join(f"{url} (retrieved {revision})" for url, revision in target.sources)),
                    (f"{model} Metadata disagreement", target.metadata_disagreement),
                    (f"{model} Metadata JSON", target.metadata_json),
                    (f"{model} off JSON", target.off_json), (f"{model} on JSON", target.on_json)))
                settings.append((f"{model} Control variants", len(variants[model])))
                for index, pair in enumerate(variants[model], 1):
                    settings.extend(((f"{model} variant {index} off JSON", pair.off_json),
                                     (f"{model} variant {index} on JSON", pair.on_json)))
            else:
                settings.append((f"{model} blocked", value.reason))
        return tuple(settings)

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
        mode = self._test_type_value()
        if self._has_results(mode):
            self._open_replacement(mode, _button)
        else:
            self._begin_selected_test()

    def _open_replacement(self, mode: str, trigger: Gtk.Widget) -> None:
        workflow = {"fingerprints": "fingerprint", "latency": "speed", "reasoning": "reasoning"}[mode]
        task = {"fingerprints": "fingerprint detection", "latency": "speed comparison", "reasoning": "reasoning check"}[mode]
        keys = tuple(value for value in (self._effective_key(), self._report_keys.get(mode, "")) if value)
        def safe(value: Any) -> str:
            text = str(value)
            for key in keys:
                text = text.replace(key, "[redacted]")
            return text
        dialog = Gtk.Window(title="Review current setup")
        dialog.add_css_class(self._window_css_class)
        dialog.set_transient_for(self)
        dialog.set_modal(True)
        dialog.set_default_size(640, 560)
        dialog.trigger = trigger
        dialog.return_page = ({"latency": "results", "fingerprints": "fingerprints", "reasoning": "reasoning"}[mode]
                              if trigger is self._result_actions[mode][0] else "setup")
        dialog.mode = mode
        dialog.scope = self._discovery_scope()
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for side in ("top", "bottom", "start", "end"):
            getattr(outer, f"set_margin_{side}")(12)
        dialog.heading = self._section_label(f"Replace the {workflow} results from this session?")
        dialog.heading.set_wrap(True)
        dialog.warning = self._caption(f"Starting another {task} clears these results. They cannot be recovered.")
        outer.append(dialog.heading)
        outer.append(dialog.warning)
        scroll = Gtk.ScrolledWindow(vexpand=True)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        fields = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        scroll.set_child(fields)
        outer.append(scroll)
        settings = self._current_test_settings(mode)
        snapshot = self._snapshots[mode]
        current_plans = _extract_variant_plans(settings)
        original_plans = _extract_variant_plans(snapshot.settings) if snapshot else {}
        current = {"Profile": self._name_entry.get_text(), "Endpoint": _safe_endpoint(self._base_entry.get_text()),
                   "Models": ", ".join(self._checked_models()), **dict(settings)}
        original = ({"Profile": snapshot.profile_name, "Endpoint": _safe_endpoint(snapshot.endpoint),
                     "Models": ", ".join(snapshot.models), **dict(snapshot.settings)} if snapshot else None)
        exact = tuple((name, value) for name, value in settings
                      if mode == "reasoning" and name.endswith((" JSON", " Sources", " Conditions",
                          " Metadata disagreement", " Control variants", " Catalog revision", " Catalog ID",
                          " Catalog support", " Starting control")))
        prompts = tuple((name, value) for name, value in settings if name in ("Prompt", "Prompts"))
        hidden = {name for name, _ in (*exact, *prompts)}
        changes: list[tuple[str, str, str]] = []
        review = "Original settings unavailable for these results. Current setup is shown below."
        if original is not None:
            changed = [name for name in dict.fromkeys((*original, *current))
                       if name not in original or name not in current or original[name] != current[name]]
            for name in changed:
                if _VARIANT_SETTING.match(name) or name.endswith(" Control variants"):
                    continue
                before, after = original.get(name, "Not recorded"), current.get(name, "Not included")
                long_value = (name in hidden or name.endswith((" JSON", " Sources", " Conditions", " Metadata disagreement"))
                              or any("\n" in str(value) or len(str(value)) > 100 for value in (before, after)))
                changes.append((name, "Changed" if long_value else _format_setting_value(before),
                                "Changed — see complete current and original settings below." if long_value else _format_setting_value(after)))
            for model in dict.fromkeys((*original_plans, *current_plans)):
                before, after = original_plans.get(model, ()), current_plans.get(model, ())
                if before != after:
                    changes.append((f"{model} planned controls", _count_text(len(before), "variant"),
                                    _count_text(len(after), "variant") + (" · Changed" if len(before) == len(after) else "")))
            review = "" if changes else "Settings are identical to the original test."
        fields.append(self._section_label("Changes from the original test"))
        dialog.current_preview = Gtk.Grid(column_spacing=12, row_spacing=8)
        for row_index, values in enumerate((("Setting", "Original", "Current"), *changes)):
            for column, value in enumerate(values):
                label = self._caption(safe(value))
                label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
                label.set_width_chars(1)
                label.set_hexpand(True)
                label.set_selectable(row_index > 0)
                if row_index == 0:
                    label.add_css_class("heading")
                dialog.current_preview.attach(label, column, row_index, 1, 1)
        if review:
            label = self._caption(safe(review))
            label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            label.set_width_chars(1)
            dialog.current_preview.attach(label, 0, 1, 3, 1)
        fields.append(dialog.current_preview)
        dialog.current_expander = Gtk.Expander(label="Complete current setup")
        dialog.current_settings = self._reading_label("Complete current settings to run")
        dialog.current_settings.set_text(safe("\n".join(f"{name}: {_format_setting_value(value)}" for name, value in current.items() if name not in hidden)))
        dialog.current_expander.set_child(dialog.current_settings)
        dialog.current_expander.set_expanded(snapshot is None)
        fields.append(dialog.current_expander)
        dialog.prompts_expander = Gtk.Expander(label="Current prompts (full text)")
        prompt_preview = self._reading_label("Full current prompts to run")
        prompt_preview.set_text(safe("\n\n".join(f"{name}: {value}" for name, value in prompts)))
        dialog.prompts_expander.set_child(prompt_preview)
        dialog.prompts_expander.set_visible(bool(prompts))
        fields.append(dialog.prompts_expander)
        dialog.controls_expander = Gtk.Expander(label="Exact planned request controls and sources")
        controls = self._reading_label("Current configured and exploratory request controls and provider sources")
        controls.set_text(safe("\n".join(f"{name}: {value}" for name, value in exact)))
        dialog.controls_expander.set_child(controls)
        dialog.controls_expander.set_visible(bool(exact))
        fields.append(dialog.controls_expander)
        dialog.original_expander = Gtk.Expander(label="Complete original test settings")
        dialog.original_preview = self._reading_label("Original test settings for retained results")
        dialog.original_preview.set_text(safe("Original settings unavailable for these results." if original is None else
                                             "\n".join(f"{name}: {_format_setting_value(value)}" for name, value in original.items())))
        dialog.original_expander.set_child(dialog.original_preview)
        fields.append(dialog.original_expander)
        footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        footer.set_halign(Gtk.Align.END)
        dialog.cancel_button = Gtk.Button(label="Cancel")
        dialog.replace_button = Gtk.Button(label="Replace and run")
        dialog.replace_button.add_css_class("destructive-action")
        footer.append(dialog.cancel_button)
        footer.append(dialog.replace_button)
        outer.append(footer)
        dialog.set_child(outer)
        dialog.set_default_widget(dialog.cancel_button)
        dialog.cancel_button.connect("clicked", lambda *_: self._finish_replacement(dialog, False))
        dialog.replace_button.connect("clicked", lambda *_: self._finish_replacement(dialog, True))
        dialog.connect("close-request", lambda *_: (self._finish_replacement(dialog, False), True)[1])
        escape = Gtk.ShortcutController()
        escape.add_shortcut(Gtk.Shortcut.new(Gtk.ShortcutTrigger.parse_string("Escape"),
            Gtk.CallbackAction.new(lambda *_: (self._finish_replacement(dialog, False), True)[1])))
        dialog.add_controller(escape)
        self._replacement_dialog = dialog
        self._replacement_pending = True
        self._update_controls()
        dialog.present()
        dialog.cancel_button.grab_focus()

    def _finish_replacement(self, dialog: Gtk.Window, accepted: bool) -> None:
        if self._replacement_dialog is not dialog or not self._replacement_pending:
            return
        self._replacement_dialog = None
        self._replacement_pending = False
        valid = dialog.mode == self._test_type_value() and dialog.scope == self._discovery_scope()
        dialog.destroy()
        self._update_controls()
        if accepted and valid:
            self._begin_selected_test()
        else:
            self._stack.set_visible_child_name(dialog.return_page)
            dialog.trigger.grab_focus()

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
        if self._test_type_value() == "reasoning":
            self._start_reasoning(base_url.rstrip("/"), models)
            return
        buffer = self._prompt_view.get_buffer()
        prompt = buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True).strip()
        protocol = self._protocol_value()
        request_usage = True if protocol == RESPONSES else self._usage_check.get_active()

        config = RunConfig(
            prompt=prompt,
            max_tokens=self._max_tokens_spin.get_value_as_int(),
            runs=self._runs_spin.get_value_as_int(),
            stall_timeout_s=float(self._stall_spin.get_value()),
            max_duration_s=float(self._duration_spin.get_value()),
            request_usage=request_usage,
            protocol=protocol,
        )
        self._capture_snapshot("latency", base_url.rstrip("/"), models, self._current_test_settings("latency"))
        api_key = self._effective_key()
        self._selected_models = list(models)
        self._speed_runs = config.runs
        self._reset_waiting_queue("latency", models)
        self._records = []
        self._selected_model = None
        self._stop_event.clear()
        self._queue_generation += 1
        self._queue_active = True
        self._progress.set_fraction(0.0)
        self._progress.set_text(f"0 of {_count_text(len(models) * config.runs, 'run')}")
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
        self._fp_progress.set_text(f"0 of {_count_text(len(models), 'model')}")
        self._reset_waiting_queue("fingerprints", models)
        self._fp_progress.set_visible(True)
        self._detection_started = time.monotonic()
        self._detection_total = len(models)
        self._detection_completed = 0
        self._detection_activity = "starting"
        self._detection_target = ""
        self._set_detection_status()
        self._queue_generation += 1
        self._queue_active = True
        self._stack.set_visible_child_name("fingerprints")
        self._rebuild_fingerprints()
        config = DetectionConfig(
            rounds=self._rounds_spin.get_value_as_int(),
            timeout_s=self._detection_timeout_spin.get_value_as_int(),
            protocol=self._protocol_value(),
        )
        self._capture_snapshot("fingerprints", base_url, models, self._current_test_settings("fingerprints"))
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
        generation = self._queue_generation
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
            self._events.put(("queue_exit", generation))

    def _on_stop(self, _button: Gtk.Button) -> None:
        if not self._queue_active or self._replacement_pending:
            return
        if self._test_type_value() == "fingerprints" and self._fingerprint_session is not None:
            self._fingerprint_session.stop()
            self._detection_activity = "stopping"
            self._set_detection_status()
        else:
            self._stop_event.set()
            status = self._reasoning_status if self._test_type_value() == "reasoning" else self._run_status
            status.set_text("Stopping after the current chunk…")
        self._stop_button.set_sensitive(False)

    def _speed_run_counts(self, summary: ModelSummary) -> tuple[int, int, int]:
        snapshot = self._snapshots["latency"]
        planned = next((int(value) for name, value in snapshot.settings if name == "Runs per model"), self._speed_runs) if snapshot else self._speed_runs
        failed = sum(record.result.status not in ("ok", "cancelled") for record in self._records if record.model == summary.model)
        return planned, failed, max(0, planned - summary.attempted)

    def _make_result_row(self, summary: ModelSummary) -> Gtk.ListBoxRow:
        row = Gtk.ListBoxRow()
        row.model_name = summary.model
        row.summary = summary
        grid = Gtk.Grid(column_spacing=8)
        grid.set_margin_start(6)
        grid.set_margin_end(6)
        planned, failed, not_run = self._speed_run_counts(summary)
        runs = f"{summary.ok}/{planned} ok"
        if failed:
            runs += f" · {failed} failed"
        if not_run:
            runs += f" · {not_run} not run"
        values = (
            summary.model,
            runs,
            _format_ms(summary.ttft_ms),
            _format_seconds(summary.total_ms),
            _format_tps(summary.tps),
        )
        for column, value in enumerate(values):
            label = Gtk.Label(label=value, xalign=0 if column == 0 else 1)
            width = COLUMNS[column][1]
            if width:
                label.set_width_chars(width)
            if column == 1:
                label.set_wrap(True)
                label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
                label.set_max_width_chars(width)
            if column == 0:
                label.set_hexpand(True)
                label.set_ellipsize(Pango.EllipsizeMode.END)
                label.set_width_chars(18)
                label.set_max_width_chars(18)
                label.set_tooltip_text(summary.model)
            grid.attach(label, column, 0, 1, 1)
        row.set_child(grid)
        row.update_property([Gtk.AccessibleProperty.LABEL], [f"Model: {summary.model}; Time to first text: {values[2]} ms; Total duration: {values[3]} s; Tokens/s: {values[4]}; Successful runs: {summary.ok} of {planned} planned; Attempted: {summary.attempted}; Failed: {failed}; Not run: {not_run}"])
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
        self._show_result_state("latency", bool(self._records), active)
        if not self._result_rows:
            self._selected_model = None
            self._detail_label.set_text("")
            self._speed_technical_label.set_text("")
            self._speed_finding_heading.set_text("")
            self._speed_interpretation.set_text("")
            self._fit_result_panes("latency")
            return
        target = self._result_rows.get(previous) if previous is not None else None
        if target is None:
            target = next(iter(self._result_rows.values()))
        self._results_list.select_row(target)
        self._fit_result_panes("latency")

    def _on_result_selected(
        self, _list_box: Gtk.ListBox, row: Gtk.ListBoxRow | None
    ) -> None:
        if row is None:
            self._speed_finding_heading.set_text("")
            self._speed_interpretation.set_text("")
            return
        self._selected_model = row.model_name
        self._render_detail(row.model_name)

    def _render_detail(self, model: str) -> None:
        row = self._result_rows.get(model)
        summary = row.summary if row is not None else None
        records = [item for item in self._records if item.model == model]
        lines: list[str] = []
        technical: list[str] = []
        self._speed_finding_heading.set_text(model if summary is not None else "")
        if summary is not None:
            planned, failed, not_run = self._speed_run_counts(summary)
            if not summary.attempted:
                interpretation = f"No runs have finished yet. {planned} planned runs remain."
            elif not summary.ok:
                interpretation = (f"None of {_count_text(summary.attempted, 'attempted run')} succeeded out of {planned} planned runs. "
                                  "Review the errors below before comparing timings.")
            else:
                interpretation = (
                    f"{summary.ok} successful of {summary.attempted} attempted and {planned} planned runs. "
                    f"Median time to first text: {_format_ms(summary.ttft_ms)} ms; median total "
                    f"duration: {_format_seconds(summary.total_ms)} s. Speed does not measure answer quality."
                )
            interpretation += self._responses_retry_hint(
                "latency",
                statuses={record.result.http_status for record in records
                          if record.result.http_status is not None},
                errors=[record.result.error for record in records if record.result.error],
            )
            self._speed_interpretation.set_text(interpretation)
            lines.append(f"Model: {model}")
            lines.append(f"Successful: {summary.ok} · Planned: {planned} · Attempted: {summary.attempted} · Failed: {failed} · Not run: {not_run}")
            technical.append(
                f"Model: {model} — {summary.ok}/{summary.attempted} ok | "
                f"First byte {_format_ms(summary.first_byte_ms)} ms | "
                f"Time to first text {_format_ms(summary.ttft_ms)} ms | "
                f"Total {_format_seconds(summary.total_ms)} s | "
                f"Tokens/s {_format_tps(summary.tps)} | "
                f"Stream-gap p95 {_format_ms(summary.gap_p95_ms)} ms | "
                f"Tokens {_format_tokens(summary.tokens)}"
            )
        for record in records:
            result = record.result
            lines.append("")
            lines.append(
                f"Run {record.run_index}: {_human_run_status(result.status)} "
                f"(HTTP {result.http_status if result.http_status is not None else DASH})"
            )
            lines.append(f"First text: {_format_ms(result.ttft_ms)} ms · Total: {_format_seconds(result.total_ms)} s · Tokens/s: {_format_tps(result.tps)}")
            technical.append(
                f"Run {record.run_index}: first byte {_format_ms(result.first_byte_ms)} ms | "
                f"Time to first text {_format_ms(result.ttft_ms)} ms | "
                f"total {_format_seconds(result.total_ms)} s"
            )
            technical.append(
                f"tokens {_format_tokens(result.tokens)} | "
                f"tok/s {_format_tps(result.tps)} | "
                f"decode tok/s {_format_tps(result.decode_tps)}"
            )
            technical.append(
                f"Stream-gaps p50 {_format_ms(result.gap_p50_ms)} ms, "
                f"p95 {_format_ms(result.gap_p95_ms)} ms, "
                f"max {_format_ms(result.gap_max_ms)} ms"
            )
            technical.append(
                f"finish_reason="
                f"{result.finish_reason if result.finish_reason is not None else DASH}"
            )
            if result.reasoning:
                lines.append(f"reasoning: {result.reasoning}")
            if result.content:
                lines.append(f"response: {result.content}")
            if result.error:
                lines.append(f"error: {result.error}")
        self._detail_label.set_text("\n".join(lines))
        self._speed_technical_label.set_text("\n".join(technical))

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
        self._sync_connection_readiness()
        self._update_controls()

    def _handle_key_error(self, message: str) -> None:
        self._expand_connection()
        session_store = SessionKeyStore()
        for profile_id, secret in self._keys.items():
            session_store.set(profile_id, "", secret)
        self._key_store = session_store
        self._key_warning = message
        self._key_status.set_tooltip_text(message)
        self._show_key_status()
        self._update_controls()

    def _finish_model_fetch(self, scope: tuple[str, str, str]) -> bool:
        self._fetching = False
        self._fetch_focus_hint = False
        self._stop_watching_models_adjustment()
        self._fetch_button.set_label("Fetch models")
        self._update_controls()
        if scope != self._discovery_scope():
            self._expand_connection()
            self._models_status.set_text("Connection changed; fetch models again")
            return False
        return True

    def _handle_models_ok(self, models: list[DiscoveredModel], scope: tuple[str, str, str]) -> None:
        if not self._finish_model_fetch(scope):
            return
        self._models_scope = scope
        self._model_discovery = {model.id: model for model in models}
        self._models_fetched_count = len(models)
        self._rebuild_models([model.id for model in models])
        self._fetch_focus_hint = bool(models)
        if models:
            self._connection_expander.set_expanded(False)
            self._sync_connection_readiness()
            self._refresh_connection_summary()
            message = f"{_count_text(len(models), 'model')} found. " + (
                "Focus moved to the first model; press Space to toggle it." if self._fetch_focus_hint
                else "Check the connection details before starting."
            )
            self._models_status.set_text(message)
            self._announce_status(message)
        else:
            self._expand_connection()
            self._models_status.set_text("No models returned. Check the Base URL and API key, then try Fetch models again.")
        if self._fetch_focus_hint:
            GLib.idle_add(self._reveal_models)

    def _clear_fetch_focus_hint(self) -> None:
        if self._fetch_focus_hint:
            self._fetch_focus_hint = False
            self._models_status.set_text(f"{_count_text(self._models_fetched_count, 'model')} found.")

    def _handle_models_error(self, message: str, scope: tuple[str, str, str]) -> None:
        if not self._finish_model_fetch(scope):
            return
        self._expand_connection()
        self._models_status.set_text(message)

    def _handle_progress(self, progress: Progress) -> None:
        self._progress.set_fraction(progress.completed / progress.total if progress.total else 0.0)
        self._progress.set_text(f"{progress.completed} of {_count_text(progress.total, 'run')}")
        if progress.kind == "run_started":
            self._update_waiting_model("latency", progress.model, f"Running run {progress.run_index} of {self._speed_runs}")
            self._run_status.set_text(
                f"{progress.model} · run {progress.run_index} · {progress.completed} of {_count_text(progress.total, 'run')} "
                "finished. Waiting for the response…"
            )
            return
        if progress.kind == "run_finished":
            if progress.record is not None:
                self._records.append(progress.record)
            self._update_waiting_model("latency", progress.model, f"Finished run {progress.run_index} of {self._speed_runs}")
            self._rebuild_results()
            result = progress.record.result if progress.record is not None else None
            detail = _human_run_status(result.status) if result is not None else "Finished"
            if result is not None and result.error:
                detail += ": " + result.error
            self._run_status.set_text(
                f"{progress.model}, run {progress.run_index}: {detail}"
            )
            return
        if progress.kind == "queue_done":
            self._queue_active = False
            self._finish_waiting_queue("latency", progress.reason)
            self._update_controls()
            if progress.reason == "auth":
                self._expand_connection()
                message = AUTH_MESSAGE
            elif progress.reason == "stopped":
                message = "Stopped. Completed runs and partial responses are kept below."
            else:
                ok_count = sum(record.result.status == "ok" for record in self._records)
                message = (f"Finished: {ok_count} of {_count_text(len(self._records), 'run')} succeeded. "
                           "Select a model to review its results.")
            self._run_status.set_text(message)
            self._progress.set_visible(False)
            self._rebuild_results()
            self._announce_status(message)

    def _handle_queue_error(self, message: str) -> None:
        self._queue_active = False
        self._finish_waiting_queue("latency", "error")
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
            elif kind in ("models_ok", "models_error"):
                generation, scope, value = payload
                if generation != self._fetch_generation or not self._fetching:
                    continue
                if kind == "models_ok":
                    self._handle_models_ok(value, scope)
                else:
                    self._handle_models_error(value, scope)
            elif kind == "progress":
                self._handle_progress(payload)
            elif kind == "detection_progress":
                self._handle_detection_progress(payload)
            elif kind == "reasoning_progress":
                self._handle_reasoning_progress(payload)
            elif kind == "reasoning_error":
                self._finish_reasoning("error", payload)
            elif kind == "reasoning_exit":
                if payload == self._queue_generation:
                    self._queue_active = False
                    self._update_controls()
            elif kind == "queue_error":
                self._handle_queue_error(payload)
            elif kind == "queue_exit":
                if payload == self._queue_generation:
                    self._queue_active = False
                    self._update_controls()
        return GLib.SOURCE_CONTINUE

    def _on_close_request(self, _window: Gtk.Window) -> bool:
        self._replacement_pending = False
        if self._replacement_dialog is not None:
            dialog = self._replacement_dialog
            self._replacement_dialog = None
            dialog.destroy()
        if self._capability_dialog is not None:
            self._capability_dialog.close()
        if not self._commit_current_profile():
            self._update_controls()
            return True
        if not self._save_config():
            self._update_controls()
            return True
        self._fetch_generation += 1
        self._fetching = False
        self._fetch_focus_hint = False
        self._stop_watching_models_adjustment()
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
            self._prompt_view,
            self._runs_spin,
            self._max_tokens_spin,
            self._stall_spin,
            self._duration_spin,
            self._usage_check,
            self._protocol_dropdown,
            self._test_type,
            self._rounds_spin,
            self._reasoning_max_tokens_spin,
            self._reasoning_timeout_spin,
            self._reasoning_sweep_check,
            self._detection_timeout_spin,
        ):
            widget.set_sensitive(not busy)
        self._usage_check.set_sensitive(
            not busy and self._protocol_value() != RESPONSES
        )
        for checkbox in self._model_checkboxes:
            checkbox.set_sensitive(not busy)
        models_ready = self._models_fetched and bool(self._model_rows) and not busy
        for widget in (self._search, self._select_all_button, self._clear_models_button):
            widget.set_sensitive(models_ready)
        self._fetch_button.set_sensitive(
            self._keys_loaded and not self._fetching and not busy
        )
        self._cancel_fetch_button.set_visible(self._fetching)
        self._cancel_fetch_button.set_sensitive(self._fetching and not busy)
        requirement = self._start_requirement()
        checked = self._checked_models()
        hint = requirement or _selected_scope_text(checked)
        full_scope = _full_scope_text(checked)
        description = f"{full_scope} {requirement}" if requirement else full_scope
        self._start_button.set_sensitive(requirement is None and not self._replacement_pending)
        self._start_hint.set_text(hint)
        self._start_hint.set_tooltip_text(requirement or full_scope)
        self._start_button.update_property([Gtk.AccessibleProperty.DESCRIPTION], [description])
        self._update_reasoning_models()
        if self._test_type_value() == "reasoning":
            eligible = self._editable_reasoning(checked)
            count = sum(value.target is not None for _, value in eligible)
            planned = sum(len(reasoning_variants(value.target, protocol=self._protocol_value(),
                                                 sweep=self._reasoning_sweep_check.get_active())) * 6
                          for _, value in eligible if value.target is not None)
            scope_text = f"{count} testable of {len(checked)} selected · up to {planned} requests"
            blocked = [f"{model}: {_reasoning_eligibility_text(value.reason)}" for model, value in eligible if value.target is None]
            full_scope = "\n".join((scope_text, _full_scope_text(checked),
                                      f"{len(blocked)} selected blocked.", *blocked))
            self._start_hint.set_text(scope_text + (f" · {len(blocked)} blocked" if blocked else "") +
                                      (f" · {requirement}" if requirement else ""))
            self._start_hint.set_tooltip_text(full_scope + (f"\n{requirement}" if requirement else ""))
            self._start_button.update_property([Gtk.AccessibleProperty.DESCRIPTION],
                                              [full_scope + (f"\n{requirement}" if requirement else "")])
        self._show_key_status()
        self._forget_button.set_sensitive(not busy and bool(self._effective_key()))
        self._results_setup_button.set_sensitive(not busy)
        self._reasoning_setup_button.set_sensitive(not busy)
        self._fp_setup_button.set_sensitive(not busy)
        for mode, buttons in self._result_actions.items():
            for button in buttons:
                button.set_sensitive(not busy)
            buttons[-1].set_sensitive(not busy and self._snapshots[mode] is not None and self._has_results(mode))
            buttons[0].get_parent().set_visible(self._snapshots[mode] is not None or self._has_results(mode))
            buttons[-1].get_parent().set_visible(self._snapshots[mode] is not None or self._has_results(mode))
        stopping = (self._fingerprint_session.stopping if self._fingerprint_session
                    else self._stop_event.is_set())
        self._stop_button.set_visible(self._queue_active)
        self._stop_button.set_sensitive(self._queue_active and not stopping)
