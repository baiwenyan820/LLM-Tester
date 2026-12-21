from __future__ import annotations

import hashlib
import os
import queue
import re
import threading
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from typing import Any, Sequence

import httpx

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gio, GLib, GObject, Gtk, Pango  # noqa: E402

from .api import CHAT_COMPLETIONS, RESPONSES, DiscoveredModel, StreamResult, fetch_models, measure_stream
from .fingerprint import (
    STALL_ERROR_PREFIX,
    DetectionConfig,
    DetectionProgress,
    FingerprintSession,
    FingerprintBankUpdateSession,
    InstalledBank,
    ModelDetection,
    UpdateProgress,
    _status_prefix,
    detector_problem,
)
from .profiles import (
    DEFAULT_PROMPT,
    URL_INVALID_ERROR,
    URL_REQUIRED_ERROR,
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

TEST_OPTIONS = (("fingerprints", "Fingerprint detection"), ("latency", "Speed comparison"))
RESULT_TITLES = {"fingerprints": "Fingerprint results", "latency": "Speed comparison results"}
DASH = "—"
FETCH_ERROR = "Could not fetch models. Check the API address and API key, then try again."
COMPACT_TABS_CSS = ".compact-tabs button { padding-left: 4px; padding-right: 4px; }"

COLUMNS: tuple[tuple[str, int, str], ...] = (
    ("Model", 0, ""),
    ("Run results", 20, "How many runs worked out of the number planned."),
    ("Starts answering", 18, "Typical wait until the model begins its reply, in seconds. Lower is faster."),
    ("Total time", 14, "Typical time until the reply finishes, in seconds. Lower is faster."),
    ("Answer speed", 17, "Typical pieces of text counted by the service per second. Higher is faster; — means unavailable."),
)
FINGERPRINT_COLUMN_WIDTHS = (18, 10, 20, 15, 16)

PROTOCOL_OPTIONS: tuple[tuple[str, str], ...] = (
    (CHAT_COMPLETIONS, "Chat Completions"),
    (RESPONSES, "Responses"),
)


def _format_ms(value: float | None) -> str:
    return DASH if value is None else f"{value:.1f}"

def _plain_seconds(value_ms: float | None, decimals: int) -> str:
    return DASH if value_ms is None else f"{value_ms / 1000:.{decimals}f} s"

def _sentence_text(text: str) -> str:
    return text[:1].upper() + text[1:] + "."


def _format_seconds(total_ms: float | None) -> str:
    return DASH if total_ms is None else f"{total_ms / 1000:.3f}"


def _format_tps(value: float | None) -> str:
    return DASH if value is None else f"{value:.1f}"

def _plain_tps(value: float | None) -> str:
    return DASH if value is None else f"about {value:.0f} pieces/s"


def _format_tokens(value: float | None) -> str:
    return DASH if value is None else f"{value:.0f}"


def _error_text(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


def _round_leader_text(indices: Sequence[int]) -> str:
    if len(indices) == 1:
        return f"round {indices[0]}"
    if len(indices) == 2:
        return f"rounds {indices[0]} and {indices[1]}"
    return "rounds " + ", ".join(str(index) for index in indices[:-1]) + f" and {indices[-1]}"

def _count_text(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _human_run_status(status: str) -> str:
    return {"ok": "Worked", "error": "Failed", "cancelled": "Cancelled"}.get(status, "Failed")

def _plain_detection_cause(
    statuses: frozenset[int], *, cancelled: bool, stalled: bool, has_error: bool
) -> tuple[str, ...]:
    causes: list[str] = []
    if statuses & {401, 403}:
        causes.append("the service rejected the API key or its permissions")
    if 429 in statuses:
        causes.append("the service is limiting requests")
    if any(status >= 500 for status in statuses):
        causes.append("the service reported a server error")
    if 404 in statuses:
        causes.append("the service did not find the request path")
    if 400 in statuses:
        causes.append("the service rejected the request")
    if stalled:
        causes.append("the endpoint stopped responding before the reply finished")
    if cancelled:
        causes.append("detection was stopped; completed replies are kept")
    if has_error or (statuses and not causes):
        causes.append("some detection work failed without a reported cause")
    return tuple(dict.fromkeys(causes))


def _plain_detection_status(result: ModelDetection) -> tuple[str, ...]:
    unknown_error = any(
        _status_prefix(text) is None and not text.startswith(STALL_ERROR_PREFIX)
        for text in result.error_texts
    )
    return _plain_detection_cause(
        result.http_statuses,
        cancelled=result.cancelled,
        stalled=result.stalled,
        has_error=unknown_error,
    )


def _plain_speed_failure(result: StreamResult) -> str:
    status = result.http_status
    if status in (401, 403):
        return "the service rejected the API key or its permissions"
    if status == 429:
        return "the service is limiting requests"
    if status is not None and status >= 500:
        return "the service reported a server error"
    if status == 404:
        return "the service did not find the request path"
    if status == 400:
        return "the service rejected the request"
    return "the request failed before a reply finished"

def _run_number_text(indices: list[int]) -> str:
    ordered = sorted(set(indices))
    if not ordered:
        return "Runs"
    if len(ordered) == 1:
        return f"Run {ordered[0]}"
    if ordered[-1] - ordered[0] == len(ordered) - 1:
        return f"Runs {ordered[0]}–{ordered[-1]}"
    return "Runs " + ", ".join(str(index) for index in ordered)

def _speed_runs_text(summary: ModelSummary, planned: int, failed: int, not_run: int) -> str:
    planned = max(planned, summary.attempted)
    stopped = max(0, summary.attempted - summary.ok - failed)
    if planned == 0:
        return "No runs planned"
    if summary.ok == planned and failed == 0 and stopped == 0:
        return "Worked" if planned == 1 else f"All {planned} worked"
    if summary.ok == 0 and failed == planned and stopped == 0:
        return "Failed" if planned == 1 else f"All {planned} failed"
    if summary.attempted == 0 and not_run > 0:
        return "Not run"
    return f"{summary.ok} of {planned} worked"

def _speed_run_breakdown(summary: ModelSummary, planned: int, failed: int, not_run: int) -> str:
    planned = max(planned, summary.attempted)
    stopped = max(0, summary.attempted - summary.ok - failed)
    if planned == 0:
        return "No runs planned"
    if summary.ok == planned and failed == 0 and stopped == 0:
        return "the run worked" if planned == 1 else f"all {planned} runs worked"
    if summary.ok == 0 and failed == planned and stopped == 0:
        return "the run failed" if planned == 1 else f"all {planned} runs failed"
    if summary.attempted == 0 and not_run > 0:
        return "not run"
    parts = [f"{summary.ok} of {planned} runs worked"]
    if failed:
        parts.append(f"{failed} failed")
    if stopped:
        parts.append(f"{stopped} stopped")
    if not_run:
        parts.append(f"{not_run} not run")
    return "; ".join(parts)


def _format_setting_value(value: str | int | float | bool) -> str:
    return "Enabled" if value is True else "Disabled" if value is False else str(value)


def _selected_scope_text(models: list[str]) -> str:
    if not models:
        return "No models selected."
    suffix = f" +{len(models) - 2}" if len(models) > 2 else ""
    return "Selected: " + ", ".join(models[:2]) + suffix


def _scope_count_text(shown: int, selected: int, hidden: int) -> str:
    if shown == 0 and selected == 0:
        return ""
    if shown == 0:
        return f"{selected} selected hidden by filter"
    text = f"{shown} shown · {selected} selected"
    return text + (f" · {hidden} selected hidden by filter" if hidden else "")

def _bank_built_date(built_at: str) -> str:
    try:
        parsed = datetime.fromisoformat(
            built_at.removesuffix("Z") + ("+00:00" if built_at.endswith("Z") else "")
        )
    except ValueError:
        return "unknown"
    return f"{parsed.strftime('%b')} {parsed.day}, {parsed.year}"


def _full_scope_text(models: list[str]) -> str:
    return "Selected: " + ", ".join(models) if models else "No models selected."


def _safe_endpoint(url: str) -> str:
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return "Invalid endpoint"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))

def _profile_display_name(profile: Profile) -> str:
    return profile.name.strip() or "Unnamed connection"

def _profile_tooltip(profile: Profile) -> str:
    display = _profile_display_name(profile)
    endpoint = _safe_endpoint(profile.base_url)
    return f"{display}\n{endpoint}" if endpoint else display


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
        self._close_review_dialog: Gtk.Window | None = None
        self._close_accepted = False
        self._updating_profiles = False
        self._loading_profile_fields = False
        self._current_profile_index = -1
        self._models_fetched = False
        self._bank_update_session: FingerprintBankUpdateSession | None = None
        self._bank_update_generation = 0
        self._bank_update_active = False
        self._bank_check_active = False
        self._bank_installed: InstalledBank | None = None
        self._bank_check_source = 0
        self._bank_close_pending = False
        self._bank_disposed = False
        self._bank_status_message = ""
        self._bank_current = False
        self._close_committed = False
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
        self._fp_auto_selecting = False
        self._fingerprint_session: FingerprintSession | None = None
        self._model_rows: list[Gtk.ListBoxRow] = []
        self._model_checkboxes: list[Gtk.CheckButton] = []
        self._stop_event = threading.Event()
        self._key_mutations = _KeyMutationQueue(
            lambda: self._key_store,
            lambda profile_id: self._events.put(("key_saved", profile_id)),
            lambda message: self._events.put(("key_error", message)),
        )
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
        self._provenance: dict[str, tuple[Gtk.Label, Gtk.Expander, Gtk.Label]] = {}
        self._result_actions: dict[str, tuple[Gtk.Button, ...]] = {}
        self._result_panes_by_mode: dict[str, Gtk.Paned] = {}
        self._waiting_queues: dict[str, Gtk.ListBox] = {}
        self._waiting_rows: dict[str, dict[str, Gtk.ListBoxRow]] = {}
        self._waiting_states: dict[str, dict[str, str]] = {}
        self._waiting_scrolls: dict[str, Gtk.ScrolledWindow] = {}
        self._waiting_boxes: dict[str, Gtk.Box] = {}
        self._waiting_copy: dict[str, tuple[Gtk.Label, Gtk.Label]] = {}
        self._queue_disclosures: dict[str, Gtk.Expander] = {}
        self._result_contents: dict[str, Gtk.Box] = {}
        self._context_separators: dict[str, Gtk.Separator] = {}
        self._speed_runs = 0
        self._copy_feedback: dict[str, Gtk.Label] = {}
        self._session_notes: dict[str, Gtk.Label] = {}
        self._copy_feedback_sources: dict[str, int] = {}
        self._setup_step = "connection"
        self._updating_setup_steps = False
        self._start_label_text = ""
        self._install_result_actions()
        self._install_setup_actions()
        self._build_ui()
        # Tab can probe the collapsed Advanced grid's unrooted spin buttons.
        self._advanced_visibility_binding = self._advanced.bind_property(
            "expanded", self._advanced.get_child(), "visible", GObject.BindingFlags.SYNC_CREATE
        )

        self._install_focus_commits()
        self._install_selection_contrast()
        self._load_initial_state()
        self._update_controls()
        self.connect("close-request", self._on_close_request)
        self._bank_check_source = GLib.timeout_add(1500, self._bank_startup_check)
        self.connect("destroy", self._dispose_bank_update)
        self._bank_window_removed_handler = application.connect("window-removed", self._on_bank_window_removed)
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
        for entry in (self._base_entry, self._key_entry):
            entry.connect("changed", lambda *_: self._update_controls())
        self._prompt_view.get_buffer().connect("changed", lambda *_: self._update_controls())
        self._stack.set_visible_child_name("setup")

    def _section_label(self, text: str) -> Gtk.Label:
        label = Gtk.Label(label=text, xalign=0)
        label.add_css_class("title-4")
        return label

    def _caption(self, text: str, *, secondary: bool = False) -> Gtk.Label:
        label = Gtk.Label(label=text, xalign=0)
        label.set_wrap(True)
        if secondary:
            label.add_css_class("dim-label")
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
            self._usage_caption.set_text("Responses always reports token counts.")
        else:
            self._usage_check.set_sensitive(True)
            self._usage_caption.set_text("Needed for reported token counts and tokens/s.")

    def _on_protocol_selected(self, _dropdown: Gtk.DropDown, _pspec: Any) -> None:
        self._sync_usage_availability()
        if self._loading_profile_fields:
            return
        self._expand_connection()
        self._refresh_connection_summary()
        self._refresh_setup_step_summaries()
        self._commit_current_profile()

    def _step_expander(self, number: int, title: str, step_key: str) -> tuple[Gtk.Expander, Gtk.Label, Gtk.Box]:
        expander = Gtk.Expander()
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        header.set_hexpand(True)
        header.append(self._section_label(f"{number}. {title}"))
        summary = Gtk.Label(xalign=1, hexpand=True)
        summary.set_ellipsize(Pango.EllipsizeMode.END)
        summary.set_width_chars(1)
        summary.add_css_class("dim-label")
        header.append(summary)
        expander.set_label_widget(header)
        expander.update_property([Gtk.AccessibleProperty.LABEL], [title])
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        content.set_margin_start(12)
        content.set_margin_end(12)
        content.set_margin_top(8)
        content.set_margin_bottom(8)
        expander.set_child(content)
        expander.connect(
            "notify::expanded",
            lambda widget, pspec, key=step_key: self._on_setup_step_expanded(key, widget, pspec),
        )
        return expander, summary, content

    def _build_setup_page(self) -> None:
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_overlay_scrolling(False)
        scroller.set_vexpand(True)
        self._setup_scroller = scroller
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        outer.append(scroller)

        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        page.set_margin_top(12)
        page.set_margin_bottom(24)
        page.set_margin_start(12)
        page.set_margin_end(12)
        scroller.set_child(page)
        scroller.get_child().set_scroll_to_focus(True)

        type_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        type_label = Gtk.Label(label="Test type", xalign=0)
        self._test_type = Gtk.DropDown(
            model=Gtk.StringList.new([label for _, label in TEST_OPTIONS])
        )
        type_label.set_mnemonic_widget(self._test_type)
        type_label.set_text_with_mnemonic("_Test type")
        type_row.append(type_label)
        type_row.append(self._test_type)
        page.append(type_row)
        self._mode_hint = self._caption("", secondary=True)
        page.append(self._mode_hint)
        self._profile_caption = self._caption("")
        self._refresh_profile_caption()
        page.append(self._profile_caption)

        self._connection_expander, self._connection_summary, connection_content = self._step_expander(
            1, "Connection", "connection"
        )
        connection_content.append(self._build_connection_step())
        page.append(self._connection_expander)

        self._models_expander, self._models_summary, models_content = self._step_expander(
            2, "Models", "models"
        )
        self._models_section = self._build_models_step()
        models_content.append(self._models_section)
        page.append(self._models_expander)

        self._start_expander, self._start_step_summary, start_content = self._step_expander(
            3, "Start", "start"
        )
        self._build_start_step(start_content)
        page.append(self._start_expander)

        action_section = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        # Keep Start and its scope visible even when the setup list needs to scroll.
        self._start_button = Gtk.Button()
        self._start_button.add_css_class("suggested-action")
        self._start_button.set_valign(Gtk.Align.CENTER)
        self._start_button.set_use_underline(True)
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
        self._usage_check.connect("toggled", lambda *_: self._setting_changed())
        self._protocol_dropdown.connect("notify::selected", self._on_protocol_selected)
        for spin in (
            self._runs_spin,
            self._max_tokens_spin,
            self._stall_spin,
            self._duration_spin,
            self._rounds_spin,
            self._detection_timeout_spin,
            self._detection_stall_spin,
        ):
            spin.connect("value-changed", lambda *_: self._setting_changed())
        self._prompt_view.get_buffer().connect(
            "changed", lambda *_: self._setting_changed()
        )

        self._stack.add_titled(outer, "setup", "Setup")

    def _setting_changed(self) -> None:
        self._schedule_config_save()
        self._refresh_setup_step_summaries()

    def _build_connection_step(self) -> Gtk.Box:
        connection_form = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        connection_form.set_hexpand(True)
        label_group = Gtk.SizeGroup(mode=Gtk.SizeGroupMode.HORIZONTAL)

        saved_grid = Gtk.Grid(column_spacing=12, row_spacing=6)
        saved_grid.set_hexpand(True)
        saved_label = Gtk.Label(label="Saved connection", xalign=0)
        self._profile_dropdown = Gtk.DropDown()
        self._profile_dropdown.set_hexpand(True)
        self._profile_dropdown.connect("notify::selected", self._on_profile_selected)
        saved_label.set_mnemonic_widget(self._profile_dropdown)
        saved_label.set_text_with_mnemonic("Saved connecti_on")
        label_group.add_widget(saved_label)
        saved_grid.attach(saved_label, 0, 0, 1, 1)
        saved_grid.attach(self._profile_dropdown, 1, 0, 1, 1)
        profile_actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._new_button = Gtk.Button(label="_New connection", use_underline=True)
        self._new_button.connect("clicked", self._on_new)
        self._delete_button = Gtk.Button(label="_Delete connection", use_underline=True)
        self._delete_button.connect("clicked", self._on_delete)
        profile_actions.append(self._new_button)
        profile_actions.append(self._delete_button)
        saved_grid.attach(profile_actions, 1, 1, 1, 1)
        connection_form.append(saved_grid)

        connection_grid = Gtk.Grid(column_spacing=12, row_spacing=6)
        connection_grid.set_hexpand(True)
        base_label = Gtk.Label(label="API address", xalign=0)
        self._base_entry = Gtk.Entry()
        self._base_entry.set_hexpand(True)
        base_label.set_mnemonic_widget(self._base_entry)
        base_label.set_text_with_mnemonic("_API address")
        label_group.add_widget(base_label)
        connection_grid.attach(base_label, 0, 0, 1, 1)
        connection_grid.attach(self._base_entry, 1, 0, 1, 1)
        self._base_url_hint = self._caption(
            "Paste the address you were given, for example https://api.example.com/v1.",
            secondary=True,
        )
        connection_grid.attach(self._base_url_hint, 1, 1, 1, 1)
        self._connection_status = Gtk.Label(xalign=0)
        self._connection_status.set_wrap(True)
        self._connection_status.set_visible(False)
        connection_grid.attach(self._connection_status, 1, 2, 1, 1)

        key_label = Gtk.Label(label="API key", xalign=0)
        self._key_entry = Gtk.PasswordEntry()
        self._key_entry.set_hexpand(True)
        key_label.set_mnemonic_widget(self._key_entry)
        key_label.set_text_with_mnemonic("API _key")
        label_group.add_widget(key_label)
        connection_grid.attach(key_label, 0, 3, 1, 1)
        connection_grid.attach(self._key_entry, 1, 3, 1, 1)

        key_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._key_status = Gtk.Label(xalign=0)
        self._key_status.set_hexpand(True)
        self._key_status.set_wrap(True)
        self._forget_button = Gtk.Button(label="_For_get key", use_underline=True)
        self._forget_button.set_visible(False)
        self._forget_button.connect("clicked", self._on_forget_key)
        key_row.append(self._key_status)
        key_row.append(self._forget_button)
        connection_grid.attach(key_row, 1, 4, 1, 1)
        connection_form.append(connection_grid)

        self._advanced_connection = Gtk.Expander(label="Advanced connection settings")
        self._advanced_connection.set_expanded(False)
        advanced_grid = Gtk.Grid(column_spacing=12, row_spacing=6)
        advanced_grid.set_hexpand(True)
        name_label = Gtk.Label(label="Connection name", xalign=0)
        self._name_entry = Gtk.Entry()
        self._name_entry.set_hexpand(True)
        name_label.set_mnemonic_widget(self._name_entry)
        name_label.set_text_with_mnemonic("_Connection name")
        label_group.add_widget(name_label)
        advanced_grid.attach(name_label, 0, 0, 1, 1)
        advanced_grid.attach(self._name_entry, 1, 0, 1, 1)
        protocol_label = Gtk.Label(label="Protocol", xalign=0)
        self._protocol_dropdown = Gtk.DropDown(
            model=Gtk.StringList.new([label for _value, label in PROTOCOL_OPTIONS])
        )
        self._protocol_dropdown.set_selected(0)
        self._protocol_dropdown.set_hexpand(True)
        protocol_label.set_mnemonic_widget(self._protocol_dropdown)
        protocol_label.set_text_with_mnemonic("_Protocol")
        label_group.add_widget(protocol_label)
        advanced_grid.attach(protocol_label, 0, 1, 1, 1)
        advanced_grid.attach(self._protocol_dropdown, 1, 1, 1, 1)
        self._protocol_help = self._caption(
            "Most connections use Chat Completions. Change this only if you were told the endpoint needs Responses.",
            secondary=True,
        )
        advanced_grid.attach(self._protocol_help, 1, 2, 1, 1)
        self._advanced_connection.set_child(advanced_grid)
        connection_form.append(self._advanced_connection)

        for entry in (self._name_entry, self._base_entry, self._key_entry):
            entry.connect("changed", self._on_connection_field_changed)
        return connection_form

    def _build_models_step(self) -> Gtk.Box:
        models_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        models_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        models_header.set_halign(Gtk.Align.END)
        self._fetch_spinner = Gtk.Spinner()
        self._fetch_spinner.set_visible(False)
        self._fetch_spinner.update_property([Gtk.AccessibleProperty.LABEL], ["Fetching models"])
        self._fetch_spinner.set_tooltip_text("Fetching models…")
        self._fetch_button = Gtk.Button(label="_Fetch models", use_underline=True)
        self._fetch_button.set_tooltip_text(
            f"Fetch models ({self._shortcut_label('fetch-models', 'Ctrl+Shift+F')})"
        )
        self._fetch_button.connect("clicked", self._on_fetch)
        self._cancel_fetch_button = Gtk.Button(label="Cancel _fetch", use_underline=True)
        self._cancel_fetch_button.set_visible(False)
        self._cancel_fetch_button.connect("clicked", self._cancel_fetch)
        models_header.append(self._fetch_spinner)
        models_header.append(self._fetch_button)
        models_header.append(self._cancel_fetch_button)
        models_section.append(models_header)

        self._models_status = Gtk.Label(xalign=0)
        self._models_status.set_wrap(True)
        models_section.append(self._models_status)

        self._models_error_details = Gtk.Expander(label="Details")
        self._models_error_details.set_visible(False)
        self._models_error_details.set_expanded(False)
        self._models_error_detail_label = self._reading_label("Fetch error details")
        self._models_error_detail_label.set_text("")
        self._models_error_details.set_child(self._models_error_detail_label)
        models_section.append(self._models_error_details)

        self._search = Gtk.SearchEntry()
        self._search.set_placeholder_text("Filter models")
        self._search.update_property([Gtk.AccessibleProperty.LABEL], ["Filter models"])
        self._search.set_tooltip_text(
            f"Filter models ({self._shortcut_label('focus-filter', 'Ctrl+F')})"
        )
        self._search.connect("search-changed", self._on_search_changed)
        models_section.append(self._search)

        models_scroll = Gtk.ScrolledWindow()
        self._models_scroll = models_scroll
        models_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        models_scroll.set_overlay_scrolling(False)
        models_scroll.set_min_content_height(96)
        models_scroll.set_max_content_height(280)
        models_scroll.set_propagate_natural_height(True)
        models_scroll.set_has_frame(True)
        self._models_list = Gtk.ListBox()
        self._models_list.set_selection_mode(Gtk.SelectionMode.NONE)
        self._models_placeholder = Gtk.ListBoxRow()
        self._models_placeholder.set_selectable(False)
        self._models_placeholder.set_activatable(False)
        placeholder_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        for side in ("top", "bottom", "start", "end"):
            getattr(placeholder_box, f"set_margin_{side}")(8)
        self._models_placeholder_label = self._caption("No models loaded yet. Fetch models to begin.")
        self._clear_filter_button = Gtk.Button(label="_Clear filter", use_underline=True)
        self._clear_filter_button.set_visible(False)
        self._clear_filter_button.set_halign(Gtk.Align.START)
        self._clear_filter_button.connect("clicked", self._on_clear_filter)
        placeholder_box.append(self._models_placeholder_label)
        placeholder_box.append(self._clear_filter_button)
        self._models_placeholder.set_child(placeholder_box)
        self._models_list.append(self._models_placeholder)
        models_scroll.set_child(self._models_list)
        models_section.append(models_scroll)

        models_actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._select_all_button = Gtk.Button(label="Select a_ll visible", use_underline=True)
        self._select_all_button.connect("clicked", self._on_select_all)
        self._clear_models_button = Gtk.Button(label="Clear _visible", use_underline=True)
        self._clear_models_button.connect("clicked", self._on_clear_models)
        for button in (self._select_all_button, self._clear_models_button):
            button.set_tooltip_text("Applies only to models matching the current filter.")
        self._models_count = Gtk.Label(xalign=1)
        self._models_count.set_hexpand(True)
        models_actions.append(self._select_all_button)
        models_actions.append(self._clear_models_button)
        models_actions.append(self._models_count)
        models_section.append(models_actions)

        self._selected_expander = Gtk.Expander()
        self._selected_expander.set_use_underline(True)
        self._selected_expander.set_label("Review selected models")
        self._selected_expander.set_expanded(False)
        self._selected_expander.set_visible(False)
        self._selected_expander.update_property([Gtk.AccessibleProperty.LABEL], ["Review selected models"])
        self._selected_list = Gtk.Label(xalign=0, selectable=True)
        self._selected_list.set_wrap(True)
        self._selected_list.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        for side, margin in (("top", 8), ("bottom", 8), ("start", 12), ("end", 12)):
            getattr(self._selected_list, f"set_margin_{side}")(margin)
        self._selected_list.set_visible(False)
        self._selected_expander.connect("notify::expanded", lambda expander, *_:
            self._selected_list.set_visible(expander.get_expanded()))
        self._selected_expander.set_child(self._selected_list)
        models_section.append(self._selected_expander)
        return models_section

    def _build_start_step(self, start_content: Gtk.Box) -> None:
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
        self._prompt_view.get_buffer().set_text(DEFAULT_PROMPT)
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

        self._advanced = Gtk.Expander(label="Advanced speed settings")
        self._advanced.set_expanded(False)
        advanced_grid = Gtk.Grid(column_spacing=12, row_spacing=8)
        advanced_grid.set_margin_top(8)

        max_tokens_label = Gtk.Label(label="Max reply length (tokens)", xalign=0)
        self._max_tokens_spin = Gtk.SpinButton.new_with_range(1, 32768, 1)
        self._max_tokens_spin.set_value(256)
        max_tokens_label.set_text_with_mnemonic("Ma_x reply length (tokens)")
        max_tokens_label.set_mnemonic_widget(self._max_tokens_spin)
        advanced_grid.attach(max_tokens_label, 0, 0, 1, 1)
        advanced_grid.attach(self._max_tokens_spin, 1, 0, 1, 1)

        stall_label = Gtk.Label(label="Stop if no data arrives (s)", xalign=0)
        self._stall_spin = Gtk.SpinButton.new_with_range(5, 600, 1)
        self._stall_spin.set_value(60)
        stall_label.set_text_with_mnemonic("Stop if no data arri_ves (s)")
        stall_label.set_mnemonic_widget(self._stall_spin)
        advanced_grid.attach(stall_label, 0, 1, 1, 1)
        advanced_grid.attach(self._stall_spin, 1, 1, 1, 1)

        duration_label = Gtk.Label(label="Maximum time per run (s)", xalign=0)
        self._duration_spin = Gtk.SpinButton.new_with_range(30, 1800, 1)
        self._duration_spin.set_value(300)
        duration_label.set_text_with_mnemonic("Maximum ti_me per run (s)")
        duration_label.set_mnemonic_widget(self._duration_spin)
        advanced_grid.attach(duration_label, 0, 2, 1, 1)
        advanced_grid.attach(self._duration_spin, 1, 2, 1, 1)

        self._usage_check = Gtk.CheckButton(label="Ask for reported token counts")
        self._usage_check.set_active(True)
        advanced_grid.attach(self._usage_check, 0, 3, 2, 1)
        self._usage_caption = self._caption(
            "Needed for reported token counts and tokens/s.", secondary=True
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
        self._detection_stall_spin = Gtk.SpinButton.new_with_range(5, 600, 1)
        self._detection_stall_spin.set_value(60)
        self._detection_stall_spin.set_tooltip_text(
            "Maximum time between response chunks before detection stops that reply."
        )
        self._detection_timeout_spin.set_tooltip_text(
            "Time allowed for each reply to start; in streaming mode this waits for the first byte."
        )
        for index, (title, widget) in enumerate((
            ("_Rounds", self._rounds_spin),
            ("Response wait lim_it (s)", self._detection_timeout_spin),
            ("Stop if no data arri_ves (s)", self._detection_stall_spin),
        )):
            label = Gtk.Label(label=title, xalign=0)
            label.set_mnemonic_widget(widget)
            label.set_text_with_mnemonic(title)
            detection_grid.attach(label, 0, index, 1, 1)
            detection_grid.attach(widget, 1, index, 1, 1)
        fingerprints.append(detection_grid)
        self._fp_settings_help = Gtk.Expander(label="What these settings mean")
        self._fp_settings_help.set_expanded(False)
        self._fp_settings_help.set_child(self._caption(
            "Each round sends three sequential number prompts. The response wait limit applies to each reply. "
            "Stop if no data arrives stops a reply when no new data arrives for that long. More rounds add "
            "another attempt at usable evidence; they do not confirm identity or combine into a stronger result.",
            secondary=True,
        ))
        fingerprints.append(self._fp_settings_help)
        bank_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._bank_status_label = Gtk.Label(label="Fingerprint library: loading…", xalign=0)
        self._bank_status_label.set_wrap(True)
        self._bank_status_label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._bank_status_label.set_selectable(True)
        self._bank_status_label.set_hexpand(True)
        self._bank_update_button = Gtk.Button(label="_Update library", use_underline=True)
        self._bank_update_button.set_tooltip_text("Check for and install the latest fingerprint library.")
        self._bank_update_button.set_valign(Gtk.Align.START)
        self._bank_update_button.connect("clicked", self._on_bank_update)
        bank_header.append(self._bank_status_label)
        bank_header.append(self._bank_update_button)
        fingerprints.append(bank_header)
        self._bank_progress = Gtk.ProgressBar()
        self._bank_progress.set_show_text(True)
        self._bank_progress.set_visible(False)
        self._bank_progress.update_property([Gtk.AccessibleProperty.LABEL], ["Fingerprint library update progress"])
        fingerprints.append(self._bank_progress)
        self._bank_technical = Gtk.Expander(label="Technical details")
        self._bank_technical.set_expanded(False)
        self._bank_technical_label = self._reading_label("Fingerprint library technical details")
        self._bank_technical_label.set_text("Fingerprint library version: unknown.")
        self._bank_technical.set_child(self._bank_technical_label)
        fingerprints.append(self._bank_technical)
        self._test_stack.add_named(fingerprints, "fingerprints")

        start_content.append(self._test_stack)

    def _discovery_scope(self) -> tuple[str, str, str]:
        profile = self._current_profile
        return (profile.id if profile else "", hashlib.sha256(self._base_entry.get_text().strip().rstrip("/").encode("utf-8")).hexdigest(), self._protocol_value())

    @staticmethod
    def _view_text(view: Gtk.TextView) -> str:
        buffer = view.get_buffer()
        return buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True)

    def _has_results(self, mode: str) -> bool:
        if mode == "latency":
            return bool(self._records)
        return bool(self._detection_results)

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
        self._results_content_stack, self._results_setup_button, self._results_waiting = self._result_empty_state(
            page, "latency", "No speed results yet",
            "Repeat one prompt to compare how quickly models start and finish responding. "
            "This measures responsiveness, not answer quality.", "Set up speed comparison"
        )
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self._result_contents["latency"] = content
        self._results_content_stack.add_named(content, "content")
        self._speed_overview = Gtk.Label(label="", xalign=0)
        self._speed_overview.set_wrap(True)
        self._speed_overview.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._speed_overview.add_css_class("heading")
        self._speed_table_note = self._caption(
            "Lower time is faster; higher answer speed is faster. Measured on this computer; "
            "includes network delays. — means unavailable."
        )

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
        self._speed_technical_label = self._reading_label("Speed comparison advanced details")
        self._speed_interpretation = self._caption("")
        self._speed_interpretation.set_focusable(True)
        self._speed_finding_heading = self._section_label("")
        self._speed_finding_heading.set_wrap(True)
        self._speed_finding_heading.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._speed_finding_heading.set_selectable(True)
        reading = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self._speed_run_details = Gtk.Expander(label="All run times")
        self._speed_run_details.set_child(self._detail_label)
        self._speed_run_details.set_expanded(False)
        self._speed_run_details.set_visible(False)
        reading.append(self._speed_run_details)
        self._speed_advanced = Gtk.Expander(label="Advanced details")
        self._speed_advanced.set_child(self._speed_technical_label)
        self._speed_advanced.connect("notify::expanded", lambda *_: self._fit_result_panes("latency"))
        reading.append(self._speed_advanced)
        self._speed_help = Gtk.MenuButton(label="What the timings mean")
        self._speed_help.set_always_show_arrow(True)
        help_label = self._caption(
            "• Starts answering: how long until the model begins its reply. Lower is faster.\n"
            "• Total time: how long until the reply finishes. Lower is faster.\n"
            "• Answer speed: how many pieces of text (called tokens by the service) arrived per second. "
            "Higher is faster; — means unavailable.\n"
            "• \"Typical\" means the middle result (median) of successful runs.\n"
            "• Measured on this computer; includes network delays. Speed does not measure answer quality."
        )
        help_popover = Gtk.Popover()
        help_popover.set_child(help_label)
        self._speed_help.set_popover(help_popover)
        self._speed_reading_scroll = Gtk.ScrolledWindow()
        self._speed_reading_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self._speed_reading_scroll.set_min_content_height(0)
        self._speed_reading_scroll.set_vexpand(False)
        self._speed_reading_scroll.set_has_frame(False)
        self._speed_reading_scroll.set_overlay_scrolling(False)
        self._speed_reading_scroll.set_propagate_natural_height(True)
        self._speed_reading_scroll.set_max_content_height(240)
        self._speed_reading_scroll.set_child(reading)

        detail_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        detail_box.append(self._speed_finding_heading)
        detail_box.append(self._speed_interpretation)
        detail_box.append(self._speed_reading_scroll)
        self._speed_detail_expander = Gtk.Expander(label="Model details")
        detail_label_widget = self._speed_detail_expander.get_label_widget()
        detail_label_widget.set_wrap(True)
        detail_label_widget.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._speed_detail_expander.set_expanded(False)
        self._speed_detail_expander.set_visible(False)
        self._speed_detail_expander.set_margin_top(8)
        self._speed_detail_expander.connect(
            "notify::expanded", lambda *_: GLib.idle_add(self._fit_result_panes, "latency")
        )
        self._speed_detail_expander.set_child(detail_box)
        content.append(self._speed_overview)
        content.append(self._speed_table_note)
        content.append(self._speed_help)
        self._result_panes("latency", content, header_grid, results_scroll, self._speed_detail_expander)
        self._speed_queue_separator = Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL)
        self._speed_queue_separator.set_visible(False)
        content.append(self._speed_queue_separator)
        self._result_context(page, "latency")
        self._results_content_stack.set_visible_child_name("empty")
        self._stack.add_titled(page, "results", RESULT_TITLES["latency"])

    def _on_test_type_selected(self, _dropdown: Gtk.DropDown, _pspec: Any) -> None:
        mode = self._test_type_value()
        self._test_stack.set_visible_child_name(mode)
        self._stop_button.set_tooltip_text(
            "Stop the detector and keep completed models." if mode == "fingerprints"
            else "Stop after the current stream chunk."
        )
        plain = {"fingerprints": "Start fingerprint detection",
                 "latency": "Start speed comparison"}[mode]
        self._start_label_text = plain
        self._start_button.set_label("_" + plain)
        self._start_button.set_use_underline(True)
        self._start_button.set_tooltip_text(
            f"{plain} ({self._shortcut_label('start-test', 'Ctrl+Enter')})"
        )
        self._mode_hint.set_text({
            "fingerprints": "Compares each model's number answers with a library of known models. "
                            "Results are likely matches, not verified identity.",
            "latency": "Measures how quickly each model starts answering and how long its answer takes. "
                       "It does not judge answer quality.",
        }[mode])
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
        self._fp_progress.add_css_class("fingerprint-progress")
        self._fp_progress.set_show_text(False)
        self._fp_progress.set_hexpand(True)
        self._fp_progress.set_visible(False)
        self._fp_progress.update_property([Gtk.AccessibleProperty.LABEL], ["Fingerprint detection progress"])
        self._fp_progress_count = self._caption("")
        self._fp_progress_count.set_valign(Gtk.Align.CENTER)
        self._fp_progress_count.set_visible(False)
        self._fp_progress_bindings = [
            self._fp_progress.bind_property("text", self._fp_progress_count, "label", GObject.BindingFlags.SYNC_CREATE),
            self._fp_progress.bind_property("visible", self._fp_progress_count, "visible", GObject.BindingFlags.SYNC_CREATE),
        ]
        self._fp_progress_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._fp_progress_row.append(self._fp_progress)
        self._fp_progress_row.append(self._fp_progress_count)
        self._fp_status = self._caption("")
        self._fp_status.set_focusable(True)
        self._fp_queue_slot = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        page.append(self._fp_progress_row)
        page.append(self._fp_status)
        page.append(self._fp_queue_slot)
        self._fp_content_stack, self._fp_setup_button, self._fp_waiting = self._result_empty_state(
            page, "fingerprints", "No fingerprint results yet",
            "Find out which model an endpoint likely uses by comparing its replies with the installed library.",
            "Set up fingerprint detection"
        )
        self._fp_queue_slot.append(self._queue_disclosures["fingerprints"])

        self._fp_finding_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self._fp_finding_box.add_css_class("card")
        for side in ("top", "bottom", "start", "end"):
            getattr(self._fp_finding_box, f"set_margin_{side}")(8)
        self._fp_model = self._caption("")
        self._fp_model.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._fp_model.set_selectable(True)
        self._fp_answer = self._section_label("")
        self._fp_answer.set_wrap(True)
        self._fp_answer.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._fp_answer.set_selectable(True)
        self._fp_caveat = self._caption("")
        self._fp_caveat.set_selectable(True)
        self._fp_problem_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self._fp_problem_box.set_visible(False)
        self._fp_problem_heading = self._section_label("What went wrong")
        self._fp_failures = self._caption("")
        self._fp_failures.set_selectable(True)
        self._fp_failures.set_focusable(True)
        self._fp_failures.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self._fp_failures.set_visible(False)
        self._fp_problem_box.append(self._fp_problem_heading)
        self._fp_problem_box.append(self._fp_failures)

        self._fp_details_expander = Gtk.Expander(label="How this result is calculated")
        self._fp_details_expander.set_expanded(False)
        details_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self._fp_help_label = self._caption(
            "• Compares replies from one round with the models in the installed fingerprint library.\n"
            "• A percentage is the library's estimate for the top match among its models, not general accuracy.\n"
            "• A percentage appears only when all three replies in a round were usable and the library can calibrate that round. Partial means some replies were unusable; Uncalibrated means the round could not be calibrated."
        )
        self._fp_probability_reason = self._caption("")
        self._fp_probability_reason.set_selectable(True)
        self._fp_probability_reason.set_visible(False)
        self._fp_found = self._caption("")
        self._fp_consistency = self._caption("")
        self._fp_consistency.set_tooltip_text(
            "Top-candidate agreement across ranked rounds. This is descriptive only and does not combine "
            "probabilities or strengthen identity evidence."
        )
        self._fp_limits = self._caption("")
        self._fp_next = self._caption("")
        for widget in (self._fp_help_label, self._fp_probability_reason,
                       self._fp_found, self._fp_consistency, self._fp_limits, self._fp_next):
            widget.set_wrap(True)
            widget.set_selectable(True)
            details_box.append(widget)
        for widget in (self._fp_found, self._fp_consistency, self._fp_limits, self._fp_next):
            widget.set_focusable(True)
        self._fp_details_expander.set_child(details_box)

        self._fp_finding_box.append(self._fp_model)
        self._fp_finding_box.append(self._fp_answer)
        self._fp_finding_box.append(self._fp_caveat)
        self._fp_finding_box.append(self._fp_problem_box)
        self._fp_finding_box.append(self._fp_details_expander)
        self._fp_finding_box.set_visible(False)

        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        content.append(self._fp_finding_box)
        header = Gtk.Grid(column_spacing=8)
        header.set_margin_start(6)
        header.set_margin_end(6)
        fp_tooltips = (
            "Endpoint model being tested.",
            "Rounds that produced a ranking / requested rounds. A ranking can be complete, partial, or uncalibrated.",
            "First candidate in the latest ranked round. Each round is ranked separately; the table shows the latest round with a ranking, not a combined result.",
            "Whether the latest ranked round is complete, partial, uncalibrated, or not usable.",
            "Match probability within the installed fingerprint library; unavailable without three valid samples and a calibrated ranking. Calibration converts a candidate's score into a probability among the models in that library, not among all possible models.",
        )
        for column, (title, tooltip) in enumerate(zip(
            ("Model", "Rounds", "Latest match", "Result", "Match in library"), fp_tooltips
        )):
            label = Gtk.Label(label=title, xalign=0 if column == 0 else 1)
            label.set_width_chars(FINGERPRINT_COLUMN_WIDTHS[column])
            label.set_hexpand(column == 0)
            label.set_tooltip_text(tooltip)
            if column == 4:
                label.update_property([Gtk.AccessibleProperty.LABEL], ["Match in library"])
            header.attach(label, column, 0, 1, 1)
        self._fp_list = Gtk.ListBox()
        self._fp_list.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self._fp_list.connect("row-selected", self._on_detection_selected)
        self._fp_list.update_property([Gtk.AccessibleProperty.LABEL], ["Fingerprint detection results"])
        adjustment = Gtk.Adjustment()
        header_scroll = Gtk.ScrolledWindow(hadjustment=adjustment)
        header_scroll.set_policy(Gtk.PolicyType.EXTERNAL, Gtk.PolicyType.NEVER)
        header_scroll.set_has_frame(False)
        header_scroll.set_child(header)
        results_scroll = Gtk.ScrolledWindow(hadjustment=adjustment)
        results_scroll.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.NEVER)
        results_scroll.set_vexpand(False)
        results_scroll.set_propagate_natural_height(True)
        results_scroll.set_overlay_scrolling(False)
        results_scroll.set_child(self._fp_list)
        table = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        table.append(header_scroll)
        table.append(results_scroll)
        self._fp_header_scroll = header_scroll
        self._fp_results_scroll = results_scroll
        content.append(table)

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
        self._fp_detail_scroll = Gtk.ScrolledWindow()
        self._fp_detail_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self._fp_detail_scroll.set_propagate_natural_height(True)
        self._fp_detail_scroll.set_max_content_height(240)
        self._fp_detail_scroll.set_min_content_height(0)
        self._fp_detail_scroll.set_has_frame(False)
        self._fp_detail_scroll.set_overlay_scrolling(False)
        self._fp_detail_scroll.set_vexpand(False)
        self._fp_detail_scroll.set_child(detail)
        self._fp_technical = Gtk.Expander(label="Technical details")
        self._fp_technical.set_expanded(False)
        self._fp_technical.set_child(self._fp_detail_scroll)
        content.append(self._fp_technical)
        self._result_context(content, "fingerprints")
        self._result_contents["fingerprints"] = content
        self._fp_page_scroll = Gtk.ScrolledWindow()
        self._fp_page_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self._fp_page_scroll.set_overlay_scrolling(False)
        self._fp_page_scroll.set_has_frame(False)
        self._fp_page_scroll.set_vexpand(True)
        self._fp_page_scroll.set_hexpand(True)
        self._fp_page_scroll.set_child(content)
        self._fp_content_stack.add_named(self._fp_page_scroll, "content")
        self._fp_content_stack.set_visible_child_name("empty")
        self._stack.add_titled(page, "fingerprints", RESULT_TITLES["fingerprints"])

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
        waiting.set_valign(Gtk.Align.START if mode == "fingerprints" else Gtk.Align.CENTER)
        message = ("Waiting for the first run to finish. Completed runs and partial responses are kept if you stop."
                   if mode == "latency" else
                   "Results appear as each model finishes. You can stop anytime and keep what has completed.")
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
        if mode == "latency":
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

    def _rounds_ranked_text(self, result: ModelDetection) -> str:
        return f"{result.scored_rounds} of {_count_text(result.requested_rounds, 'round')} ranked"

    def _fingerprint_outcome(self, result: ModelDetection) -> tuple[str, bool]:
        round_errored = any(round_.error or round_.sample_errors for round_ in result.rounds)
        rounds = self._rounds_ranked_text(result)
        if result.cancelled:
            return f"Stopped · {rounds}.", round_errored
        errored = bool(result.error or round_errored)
        if errored:
            causes = _plain_detection_status(result)
            cause = _sentence_text(causes[0]) if causes else ""
            suffix = f" · {cause}" if cause else ""
            return f"Finished with errors · {rounds}{suffix}", errored
        return f"Finished · {rounds}.", False

    def _finish_waiting_queue(self, mode: str, reason: str) -> None:
        latest_runs = {record.model: record for record in self._records} if mode == "latency" else {}
        detections = {result.model: result for result in self._detection_results} if mode == "fingerprints" else {}
        records_by_model = ({model: [record for record in self._records if record.model == model]
                             for model in self._waiting_states[mode]} if mode == "latency" else {})
        counts = {"Finished": 0, "Finished with errors": 0, "Finished with failures": 0, "Failed": 0, "Stopped": 0, "Not run": 0}
        stopped_errors = 0
        for model, current in self._waiting_states[mode].items():
            started = current.startswith("Running")
            errored = False
            if mode == "fingerprints":
                result = detections.get(model)
                if result is None:
                    if started and reason == "error":
                        state = "Finished with errors · no result returned."
                    elif started:
                        state = "Stopped · no result returned."
                    else:
                        state = "Not run"
                else:
                    state, errored = self._fingerprint_outcome(result)
                key = ("Finished with errors" if state.startswith("Finished with errors") else
                       "Finished" if state.startswith("Finished") else
                       "Stopped" if state.startswith("Stopped") else "Not run")
            else:
                latest = latest_runs.get(model)
                if latest is None:
                    if started:
                        if reason == "error":
                            state = "Error before a result was recorded."
                            key = "Stopped"
                            errored = True
                        else:
                            state = "Stopped before a result was recorded."
                            key = "Stopped"
                    else:
                        state = "Not run"
                        key = "Not run"
                else:
                    records = records_by_model[model]
                    ok = sum(record.result.status == "ok" for record in records)
                    failed = sum(record.result.status not in ("ok", "cancelled") for record in records)
                    stopped_runs = sum(record.result.status == "cancelled" for record in records)
                    completed = latest.run_index == self._speed_runs and latest.result.status != "cancelled"
                    if completed and ok == self._speed_runs and failed == 0 and stopped_runs == 0:
                        state = ("The run worked." if self._speed_runs == 1
                                 else f"All {self._speed_runs} runs worked.")
                        key = "Finished"
                    elif completed and ok == 0 and failed == self._speed_runs:
                        state = ("The run failed." if self._speed_runs == 1
                                 else f"All {self._speed_runs} runs failed.")
                        key = "Failed"
                        errored = True
                    elif completed and ok > 0:
                        parts = [f"{ok} of {self._speed_runs} runs worked"]
                        if failed:
                            parts.append(f"{failed} failed")
                        if stopped_runs:
                            parts.append(f"{stopped_runs} stopped")
                        state = "; ".join(parts) + "."
                        key = "Finished with failures" if failed else "Finished"
                        errored = failed > 0
                    else:
                        parts = [f"{ok} of {self._speed_runs} runs worked"]
                        if failed:
                            parts.append(f"{failed} failed")
                        if stopped_runs:
                            parts.append(f"{stopped_runs} stopped")
                        not_run = max(0, self._speed_runs - latest.run_index)
                        if not_run:
                            parts.append(f"{not_run} not run")
                        state = "Stopped: " + "; ".join(parts) + "."
                        key = "Stopped"
                        errored = failed > 0
            self._update_waiting_model(mode, model, state)
            counts[key] += 1
            if key == "Stopped" and errored:
                stopped_errors += 1
        parts = []
        keys = (("Finished", "Finished with failures", "Failed", "Stopped", "Not run")
                if mode == "latency" else
                ("Finished", "Finished with errors", "Stopped", "Not run"))
        for key in keys:
            if not counts[key]:
                continue
            if mode == "latency":
                count = counts[key]
                if key == "Finished":
                    part = f"{count} finished"
                elif key == "Finished with failures":
                    part = f"{count} finished with failed runs"
                elif key == "Failed":
                    part = f"{count} failed"
                elif key == "Stopped":
                    if not stopped_errors:
                        part = f"{count} stopped"
                    elif stopped_errors == count:
                        part = ("1 stopped after a failed run" if count == 1
                                else f"{count} stopped after failed runs")
                    else:
                        part = f"{count} stopped ({stopped_errors} with failed runs)"
                else:
                    part = f"{count} not run"
            else:
                if key == "Finished":
                    part = f"{counts[key]} finished"
                elif key == "Finished with errors":
                    part = f"{counts[key]} finished with errors"
                elif key == "Stopped":
                    part = f"{counts[key]} stopped"
                    if stopped_errors:
                        part += f" ({stopped_errors} with errors)"
                else:
                    part = f"{counts[key]} not run"
            parts.append(part)
        summary = "Queue history — " + " · ".join(parts)
        disclosure = self._queue_disclosures[mode]
        disclosure.get_label_widget().set_text(summary)
        disclosure.update_property([Gtk.AccessibleProperty.LABEL], [summary])
        disclosure.set_expanded(False)
        disclosure.set_visible(bool(self._waiting_rows[mode]))

    def _show_result_state(self, mode: str, has_results: bool, active: bool) -> None:
        stack = {"latency": self._results_content_stack, "fingerprints": self._fp_content_stack}[mode]
        disclosure = self._queue_disclosures[mode]
        target = self._result_contents[mode] if has_results else self._waiting_boxes[mode]
        has_queue = bool(self._waiting_rows[mode])
        if mode == "fingerprints":
            if disclosure.get_parent() is not self._fp_queue_slot:
                if disclosure.get_parent() is not None:
                    disclosure.get_parent().remove(disclosure)
                self._fp_queue_slot.append(disclosure)
        elif mode == "latency" and has_results:
            separator = self._speed_queue_separator
            if disclosure.get_parent() is not target or disclosure.get_prev_sibling() is not separator:
                if disclosure.get_parent() is not None:
                    disclosure.get_parent().remove(disclosure)
                target.append(disclosure)
            separator.set_visible(has_queue)
        else:
            if disclosure.get_parent() is not target:
                if disclosure.get_parent() is not None:
                    disclosure.get_parent().remove(disclosure)
                target.append(disclosure)
            if mode == "latency":
                self._speed_queue_separator.set_visible(False)
        if mode == "fingerprints":
            self._fp_queue_slot.set_visible(has_queue)
        disclosure.set_visible(has_queue)
        heading, explanation = self._waiting_copy[mode]
        heading.set_text("Waiting for the first result" if active else "No results finished")
        if active:
            explanation.set_text(
                "Waiting for the first run to finish. Completed runs and partial responses are kept if you stop."
                if mode == "latency" else
                "Results appear as each model finishes. You can stop anytime and keep what has completed."
            )
        else:
            explanation.set_text(
                "Open Queue history to review each model, or return to Setup to try again."
                if mode == "latency" else
                "Review each model in Queue history above, or return to Setup to try again."
            )
        stack.set_visible_child_name("content" if has_results else "waiting" if active or has_queue else "empty")
        self._session_notes[mode].set_visible(has_results)
        context_separator = self._context_separators.get(mode)
        if context_separator is not None:
            context_separator.set_visible(has_results)
        title = RESULT_TITLES[mode]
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
        if mode == "latency":
            context_separator = Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL)
            context_separator.set_visible(False)
            page.append(context_separator)
            self._context_separators[mode] = context_separator
        page.append(summary)
        page.append(disclosure)
        self._provenance[mode] = (summary, disclosure, settings)
        note = self._caption("Results stay in this window only. Copy the report to keep them.")
        note.set_visible(False)
        self._session_notes[mode] = note
        page.append(note)
        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons = []
        tooltips = {
            "run": f"Runs current Setup, not the original test settings; review inputs before replacing results. ({self._shortcut_label('run-again', 'Ctrl+R')})",
            "models": f"Select models in Setup. ({self._shortcut_label('change-models', 'Ctrl+M')})",
            "setup": f"Return to Setup without starting a test. ({self._shortcut_label('back-to-setup', 'Alt+Left')})",
        }
        for label, action in (("Replace results and run", "run"), ("Change models", "models"), ("Back to Setup", "setup")):
            button = Gtk.Button(label=label)
            if action == "run":
                button.add_css_class("destructive-action")
            button.connect("clicked", lambda _, action=action: self._result_action(mode, action))
            button.set_tooltip_text(tooltips[action])
            buttons.append(button)
        copy = Gtk.Button(label="Copy speed report" if mode == "latency" else "Copy fingerprint report")
        copy.set_tooltip_text("Copy original settings and evidence; excludes prompts, generated text, extra service details, and credentials."
                              f" ({self._shortcut_label('copy-results', 'Ctrl+Shift+C')})")
        copy.connect("clicked", lambda *_: self._copy_result_report(mode))
        actions.append(copy)
        feedback = self._caption("")
        feedback.set_visible(False)
        feedback.set_hexpand(True)
        actions.append(feedback)
        for button in (buttons[1], buttons[2], buttons[0]):
            actions.append(button)
        page.append(actions)
        self._copy_feedback[mode] = feedback
        self._result_actions[mode] = (*buttons, copy)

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
        original = snapshot.profile_name or snapshot.endpoint
        summary_text = f"Original test: {original}" + (" · Responses" if protocol == "Responses" else "")
        summary.set_text(safe(summary_text))
        summary.set_tooltip_text(summary.get_text())
        detail.set_text(safe("\n".join((f"Connection: {snapshot.profile_name}", f"Endpoint: {snapshot.endpoint}",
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
                 f"Connection: {snapshot.profile_name}", f"Endpoint: {_safe_endpoint(snapshot.endpoint)}",
                 "Models: " + ", ".join(snapshot.models), "", "Original test settings"]
        allowed = {"Protocol", "Runs per model", "Max reply length (tokens)",
                   "Stop if no data arrives (s)", "Maximum time per run (s)",
                   "Ask for reported token counts", "Rounds", "Response wait limit (s)",
                   "Samples per round", "Parallel responses", "Update check"}
        for name, value in snapshot.settings:
            if name in allowed:
                lines.append(f"{name}: {_format_setting_value(value)}")
        settings = dict(snapshot.settings)
        if "Prompt" in settings:
            lines.append("Prompt: one shared prompt (text excluded)")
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
        else:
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
                    lines.append(self._cross_round_consistency(result))
                    for round_ in result.rounds:
                        lines.append(f"Round {round_.index}: {round_.label} · Samples used: {round_.used_outputs}/{round_.sample_count} · Errors: {len(round_.sample_errors) + bool(round_.error)}")
                lines.append("Outcome: " + outcomes.get(model, "No terminal outcome recorded").split(" · ")[0])
            caveat = "Rankings and calibrated probabilities are relative to the installed fingerprint library, not verified upstream identity or general accuracy. Probability requires three valid samples and a calibrated ranking. — means unavailable. Cross-round consistency reports top-candidate agreement across ranked rounds with an identified candidate; it does not combine probabilities or strengthen identity evidence."
        lines.extend(("", "Evidence limitations", caveat,
                      "Session-only evidence. Full prompts, generated text, extra service details, and credentials are excluded."))
        report = "\n".join(lines)
        for key in (self._report_keys.get(mode, ""), self._effective_key()):
            if key:
                report = report.replace(key, "[redacted]")
        return report

    def _copy_result_report(self, mode: str) -> None:
        if self._bank_update_active or self._bank_close_pending or self._queue_active or self._replacement_pending or not self._has_results(mode):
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
                "in Setup, then choose Replace results and run.")

    def _install_setup_actions(self) -> None:
        application = self.get_application()
        for name, shortcut, handler in (
            ("start-test", "<Control>Return", self._activate_start_shortcut),
            ("fetch-models", "<Control><Shift>f", self._activate_fetch_shortcut),
            ("focus-filter", "<Control>f", self._activate_filter_shortcut),
        ):
            simple = Gio.SimpleAction.new(name, None)
            simple.connect("activate", lambda _action, _parameter, handler=handler: handler())
            self.add_action(simple)
            if application is not None:
                application.set_accels_for_action(f"win.{name}", [shortcut])

    def _activate_start_shortcut(self) -> None:
        if self._stack.get_visible_child_name() == "setup":
            self._on_start(self._start_button)

    def _activate_fetch_shortcut(self) -> None:
        if self._stack.get_visible_child_name() == "setup" and self._fetch_button.get_sensitive():
            self._on_fetch(self._fetch_button)

    def _activate_filter_shortcut(self) -> None:
        if self._stack.get_visible_child_name() != "setup":
            return
        if self._search.get_sensitive():
            self._search.grab_focus()
        else:
            self._focus_models()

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
        if (page not in ("results", "fingerprints") or self._bank_update_active or self._bank_close_pending
                or self._queue_active or self._replacement_pending or self._close_review_dialog is not None):
            return
        mode = {"results": "latency", "fingerprints": "fingerprints"}[page]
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
        if self._bank_update_active or self._bank_close_pending or self._queue_active or self._replacement_pending or self._close_review_dialog is not None:
            return
        self._setup_workflow(mode)
        if action == "run":
            self._on_start(self._result_actions[mode][0])
        elif action == "models":
            self._focus_models()
            if not self._model_rows:
                self._on_fetch(self._fetch_button)

    def _focus_models(self) -> None:
        self._show_setup_step("models")
        target = next((box for row, box in zip(self._model_rows, self._model_checkboxes) if row.get_visible()),
                      self._search if self._model_rows else self._fetch_button)
        target.grab_focus()
        GLib.idle_add(self._ensure_models_visible)
        if self._setup_scroller.get_mapped():
            GLib.timeout_add(50, self._ensure_models_visible)

    def _reveal_models(self) -> bool:
        if not self._fetch_focus_hint:
            return GLib.SOURCE_REMOVE
        self._show_setup_step("models")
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
        for listbox in (self._fp_list, self._results_list):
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
        parts = [COMPACT_TABS_CSS,
                 f".{self._window_css_class} entry > text > placeholder {{ opacity: 0.55; font-style: italic; }}",
                 f".{self._window_css_class} progressbar.fingerprint-progress > trough {{ min-height: 10px; }}"]
        if chosen is not None:
            red, green, blue = (round(value * 255) for value in chosen)
            parts.append(f".{self._selection_class} row:selected label {{ color: rgb({red}, {green}, {blue}); }}")
        if self._active_theme_name() in ("Breeze", "Breeze-Dark"):
            parts.append(f".{self._window_css_class} scrollbar.vertical slider {{ min-width: 8px; }}")
            parts.append(f".{self._window_css_class} scrollbar.horizontal slider {{ min-height: 8px; }}")
        error = self._theme_color("error_color")
        if error is not None:
            foreground = _selection_foreground(error, (1.0, 1.0, 1.0), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))) or (1.0, 1.0, 1.0)
            bg = tuple(round(value * 255) for value in error)
            fg = tuple(round(value * 255) for value in foreground)
            parts.append(
                f".{self._window_css_class} button.destructive-action {{ "
                f"background-image: none; "
                f"background-color: rgb({bg[0]}, {bg[1]}, {bg[2]}); "
                f"color: rgb({fg[0]}, {fg[1]}, {fg[2]}); }}"
            )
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
        detail: Gtk.Widget
    ) -> None:
        adjustment = Gtk.Adjustment()
        header_scroll = Gtk.ScrolledWindow(hadjustment=adjustment)
        header_scroll.set_policy(Gtk.PolicyType.EXTERNAL, Gtk.PolicyType.NEVER)
        header_scroll.set_child(header)
        results_scroll.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        results_scroll.set_hadjustment(adjustment)
        results_scroll.set_overlay_scrolling(False)
        upper = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        upper.append(header_scroll)
        upper.append(results_scroll)
        lower = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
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
        rows = self._result_rows
        measured_rows = tuple(islice(rows.values(), 4))
        widgets = (paned.header_widget, *measured_rows)
        width = max(paned.get_width(), *(widget.measure(Gtk.Orientation.HORIZONTAL, -1)[0] for widget in widgets))
        header_height = paned.header_widget.measure(Gtk.Orientation.VERTICAL, width)[1]
        row_heights = [row.measure(Gtk.Orientation.VERTICAL, width)[1] for row in measured_rows]
        lower = paned.get_end_child()
        lower_minimum = max(1, lower.measure(Gtk.Orientation.VERTICAL, width)[0]) if lower is not None else 1
        table_minimum = sum(row_heights[:2]) + (8 if row_heights else 0)
        minimum = header_height + table_minimum
        for scroller, height in ((paned.header_scroll, header_height), (paned.results_scroll, table_minimum)):
            if scroller.get_min_content_height() != height:
                scroller.set_min_content_height(height)
        desired = header_height + sum(row_heights) + (8 if row_heights else 0)
        expander = getattr(self, "_speed_detail_expander", None)
        expanded = expander is not None and expander.get_expanded()
        if paned.get_height() > 0:
            available = paned.get_height() - lower_minimum
            fitted_desired = header_height
            for count in range(1, len(row_heights) + 1):
                candidate = header_height + sum(row_heights[:count]) + 8
                if candidate > available:
                    break
                fitted_desired = candidate
            if not expanded:
                position = max(minimum, available)
            elif available >= minimum:
                position = max(minimum, min(fitted_desired, available))
            else:
                position = minimum
        else:
            position = max(minimum, desired)
        if paned.get_position() != position:
            paned.set_position(position)
        paned.queue_allocate()

    def _setup_workflow(self, mode: str) -> None:
        if self._bank_update_active or self._bank_close_pending or self._queue_active or self._replacement_pending:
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
            return "Complete"
        return {
            "Partial ranking": "Partial",
            "No identified reply": "Not usable yet",
            "Uncalibrated ranking": "Uncalibrated",
        }.get(result.evidence_status, "No ranking")

    def _probability_unavailable_reason(self, result: ModelDetection) -> str:
        latest = result.latest_scored_round
        if latest is None:
            return "No percentage because no round produced a usable ranking."
        if result.calibrated_probability is not None:
            return ""
        if result.evidence_status == "Partial ranking":
            return (
                f"No percentage because only {latest.used_outputs} of {latest.sample_count} "
                "replies in that round were valid."
            )
        if result.evidence_status == "Uncalibrated ranking":
            return "No percentage because the library could not calculate one from this round's scores."
        if result.evidence_status == "No identified reply":
            return "No percentage because the replies did not look like normal model output."
        return "No percentage because no calibrated ranking is available."

    def _answer_and_caveat(self, result: ModelDetection) -> tuple[str, str]:
        latest = result.latest_scored_round
        probability = result.calibrated_probability
        if latest is not None:
            display_name = latest.candidates[0].display_name
            if probability is not None:
                return (
                    f"Likely {display_name} — {probability:.0%} within the installed library",
                    "Within the installed library only; this does not verify the endpoint's identity.",
                )
            if result.evidence_status == "Partial ranking":
                return (
                    f"Possible match: {display_name}",
                    "No percentage: only some replies in this round were valid. This compares only "
                    "the installed library and does not verify identity.",
                )
            if result.evidence_status == "Uncalibrated ranking":
                return (
                    f"Possible match: {display_name}",
                    "No percentage: the library could not calculate one from this round's scores. "
                    "This compares only the installed library and does not verify identity.",
                )
            if result.evidence_status == "No identified reply":
                return (
                    "No usable model match",
                    "The replies did not look like normal model output. This does not verify the "
                    "endpoint's identity.",
                )
        causes = _plain_detection_status(result)
        if (result.http_statuses or result.stalled or result.error_texts) and causes:
            if result.http_statuses:
                action = self._detection_recovery_action(result.http_statuses)
                action += self._responses_retry_hint(
                    "fingerprints", statuses=set(result.http_statuses)
                )
            elif result.stalled:
                action = ("Check the endpoint or raise Stop if no data arrives (s) in Setup, "
                          "then choose Replace results and run.")
            else:
                action = "Review Technical details, fix the cause, then choose Replace results and run."
            return "No result this time", f"Nothing was ranked for this model. {action}"
        if result.cancelled:
            return (
                "Detection was stopped before a model could be identified",
                "Nothing was ranked for this model. Choose Replace results and run to try again.",
            )
        return (
            "No model match could be scored from these replies",
            "Check that the endpoint returns usable replies, then try again.",
        )

    def _clear_fingerprint_finding(self) -> None:
        self._fp_finding_box.set_visible(False)
        self._fp_model.set_text("")
        self._fp_answer.set_text("")
        self._fp_caveat.set_text("")
        self._fp_probability_reason.set_text("")
        self._fp_probability_reason.set_visible(False)
        for label in (self._fp_found, self._fp_consistency, self._fp_limits, self._fp_next):
            label.set_text("")
        self._fp_next.set_visible(True)
        self._fp_failures.set_text("")
        self._fp_failures.set_visible(False)
        self._fp_problem_box.set_visible(False)
        self._fp_detail_buffer.set_text("")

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
            latest_candidate = (
                DASH if result.evidence_status == "No identified reply"
                else latest.candidates[0].display_name if latest else DASH
            )
            values = (
                result.model,
                f"{result.scored_rounds} of {result.requested_rounds}",
                latest_candidate,
                self._evidence_label(result),
                f"{result.calibrated_probability:.0%}" if result.calibrated_probability is not None else DASH,
            )
            for column, (value, width) in enumerate(zip(values, FINGERPRINT_COLUMN_WIDTHS)):
                label = Gtk.Label(label=value, xalign=0 if column == 0 else 1)
                if width:
                    label.set_width_chars(width)
                if column == 1:
                    label.set_tooltip_text(
                        f"{result.scored_rounds} of {_count_text(result.requested_rounds, 'requested round')} produced a ranking."
                    )
                elif column == 4:
                    label.set_tooltip_text(
                        "Match probability within the installed fingerprint library."
                        if result.calibrated_probability is not None else
                        "Unavailable: requires three valid samples and a calibrated ranking with a valid probability."
                    )
                elif column == 2 and result.evidence_status == "No identified reply":
                    label.set_tooltip_text("The replies did not look like normal model output.")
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
                    if not (column == 2 and result.evidence_status == "No identified reply"):
                        label.set_tooltip_text(value if value != DASH else "No round produced a candidate ranking.")
                label.set_hexpand(column == 0)
                grid.attach(label, column, 0, 1, 1)
            row.set_child(grid)
            result_probability = f"{result.calibrated_probability:.0%}" if result.calibrated_probability is not None else "unavailable"
            row.update_property([Gtk.AccessibleProperty.LABEL], [
                f"Model: {result.model}; Rounds: {result.scored_rounds} of {result.requested_rounds} produced a ranking; "
                f"Latest match: {values[2]}; Result: {values[3]}; Match in library: {result_probability}"
            ])
            self._detection_rows[result.model] = row
            self._fp_list.append(row)
        active = self._queue_active and self._test_type_value() == "fingerprints"
        self._show_result_state("fingerprints", bool(self._detection_rows), active)
        if not self._detection_rows:
            self._selected_detection_model = None
            self._clear_fingerprint_finding()
            return
        target = self._detection_rows.get(previous) if previous else None
        self._fp_auto_selecting = True
        try:
            self._fp_list.select_row(target or next(iter(self._detection_rows.values())))
        finally:
            self._fp_auto_selecting = False

    def _on_detection_selected(
        self, _list_box: Gtk.ListBox, row: Gtk.ListBoxRow | None
    ) -> None:
        if row is None:
            self._clear_fingerprint_finding()
            return
        self._selected_detection_model = row.model_name
        result = next(item for item in self._detection_results if item.model == row.model_name)
        ans = self._answer_and_caveat(result)
        answer, caveat = ans
        self._fp_model.set_text(f"Model: {result.model}")
        self._fp_answer.set_text(answer)
        self._fp_caveat.set_text(caveat)
        self._fp_finding_box.set_visible(True)
        reason = self._probability_unavailable_reason(result)
        self._fp_probability_reason.set_text(reason)
        self._fp_probability_reason.set_visible(bool(reason))
        found, limits, next_step = self._detection_reading(result)
        self._fp_found.set_text(found)
        self._fp_consistency.set_text(self._cross_round_consistency(result))
        self._fp_limits.set_text(limits)
        ranked = result.latest_scored_round is not None
        self._fp_next.set_text(next_step if ranked else "")
        self._fp_next.set_visible(ranked)
        causes = _plain_detection_status(result)
        if result.cancelled and not (result.http_statuses or result.stalled or result.error_texts):
            causes = ()
        problems = "\n".join(_sentence_text(clause) for clause in causes)
        self._fp_failures.set_text(problems)
        self._fp_failures.set_visible(bool(problems))
        self._fp_problem_box.set_visible(bool(problems))
        lines: list[str] = [f"Model: {result.model}",
                            f"Fingerprint library: {result.bank_models if result.bank_models is not None else DASH} models."]
        if result.error:
            lines.append(f"Error: {result.error}")
        if result.cancelled:
            lines.append("Detection was stopped; completed rounds are retained.")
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
                lines.append(f"Round {round_result.index}: {round_result.error}")
            for index, error in round_result.sample_errors:
                lines.append(f"Round {round_result.index}, sample {index}: {error}")
        if not result.rounds:
            lines.append("No rounds were returned.")
        self._fp_detail_buffer.set_text("\n".join(lines))
        if not self._fp_auto_selecting and self._fp_finding_box.get_mapped():
            self._announce_status(
                f"{result.model}: {answer}. {caveat}" if caveat else f"{result.model}: {answer}"
            )

    def _detection_found(self, result: ModelDetection) -> str:
        latest = result.latest_scored_round
        if latest is None:
            return (f"Found: no candidate ranking in {result.scored_rounds} of "
                    f"{_count_text(result.requested_rounds, 'requested round')}.")
        label = {
            "Complete ranking": "a complete ranking",
            "Partial ranking": "a ranking from some usable replies",
            "Uncalibrated ranking": "a ranking without a percentage",
            "No identified reply": "a ranking, but the replies did not look like normal language-model output",
        }.get(result.evidence_status, "a ranking without a percentage")
        return f"Found: round {latest.index} produced {label}."

    def _detection_limits(self, result: ModelDetection) -> str:
        latest = result.latest_scored_round
        if latest is None:
            return "Limits: without a ranked round there is no fingerprint evidence for this model."
        limits = "Limits: this result covers only models in the fingerprint library."
        if result.scored_rounds < result.requested_rounds:
            limits += (f" Only {result.scored_rounds} of "
                       f"{_count_text(result.requested_rounds, 'requested round')} produced a ranking.")
        return limits

    def _detection_recovery_action(self, statuses: frozenset[int]) -> str:
        if statuses & {401, 403}:
            return "Check the key and access in Setup, then choose Replace results and run."
        if 429 in statuses:
            return "Wait, then choose Replace results and run."
        if any(status >= 500 for status in statuses):
            return ("Retry later; if it keeps failing, check the connection, then choose Replace results "
                    "and run.")
        if 404 in statuses:
            return "Check the Base URL and Protocol in Setup, then choose Replace results and run."
        if 400 in statuses:
            return "Review Protocol and the round settings, then choose Replace results and run."
        return ("Review the errors in Technical details, then check the endpoint and Protocol in Setup, "
                "then choose Replace results and run.")

    def _detection_recovery(self, statuses: frozenset[int]) -> str:
        if statuses & {401, 403}:
            cause = "the service rejected the API key or its permissions"
        elif 429 in statuses:
            cause = "the service is limiting requests"
        elif any(status >= 500 for status in statuses):
            cause = "the service reported a server error"
        elif 404 in statuses:
            cause = "the service did not find the request path"
        elif 400 in statuses:
            cause = "the service rejected the request"
        else:
            cause = "the request failed"
        return f"Next: {cause}. {self._detection_recovery_action(statuses)}"

    def _detection_next(self, result: ModelDetection) -> str:
        latest = result.latest_scored_round
        status = result.evidence_status
        if result.cancelled:
            return ("Next: detection was stopped and completed rounds are kept; choose Replace results "
                    "and run to finish the remaining rounds.")
        statuses = result.http_statuses
        if statuses:
            return self._detection_recovery(statuses) + self._responses_retry_hint(
                "fingerprints", statuses=set(statuses)
            )
        if result.stalled:
            return ("Next: the endpoint stopped responding before the reply finished. Check the endpoint "
                    "or raise Stop if no data arrives (s) in Setup, then choose Replace results and run.")
        if result.error_texts:
            return ("Next: some detection work failed without a reported cause. Review What went wrong, "
                    "fix the cause, then choose Replace results and run.")
        if status == "Partial ranking" and latest is not None:
            return (f"Next: only {latest.used_outputs} of {latest.sample_count} replies in that round "
                    "were valid; review What went wrong or Technical details, then choose Replace results "
                    "and run.")
        if status == "No identified reply":
            return "Next: check the endpoint and Protocol in Setup, then choose Replace results and run."
        if status == "Uncalibrated ranking":
            return "Next: treat this as a lead only, not a probability."
        if latest is None:
            return ("Next: check the endpoint and Protocol, confirm the model returns usable replies, "
                    "then choose Replace results and run. More rounds add another attempt at usable "
                    "evidence; they do not confirm identity or combine into a stronger result.")
        return "Next: treat this as a lead, not proof of identity."

    def _cross_round_consistency(self, result: ModelDetection) -> str:
        leaders = result.round_leader_counts
        if not leaders:
            return "Cross-round consistency: unavailable — no ranked round had an identified candidate."
        total = sum(len(leader.round_indices) for leader in leaders)
        if total == 1:
            return (
                "Cross-round consistency: unavailable — needs at least two ranked rounds with an identified "
                "candidate (1 available)."
            )
        if len(leaders) == 1:
            leader = leaders[0]
            return (
                f"Cross-round consistency: consistent — {leader.display_name} led all {total} ranked rounds "
                "with an identified candidate."
            )
        parts = "; ".join(
            f"{leader.display_name} led {_round_leader_text(leader.round_indices)}"
            for leader in leaders
        )
        return f"Cross-round consistency: mixed — {parts}."

    def _detection_reading(self, result: ModelDetection) -> tuple[str, str, str]:
        return (self._detection_found(result), self._detection_limits(result),
                self._detection_next(result))

    def _set_detection_status(self) -> None:
        if self._detection_started is None:
            return
        elapsed = int(time.monotonic() - self._detection_started)
        if self._detection_target:
            self._fp_status.set_text(
                f"Testing {self._detection_target} — {self._detection_activity} · {elapsed}s"
            )
        else:
            self._fp_status.set_text("Starting fingerprint detection…")

    def _detection_tick(self) -> bool:
        if self._bank_disposed:
            return GLib.SOURCE_REMOVE
        if self._fingerprint_session is not None:
            self._set_detection_status()
        return GLib.SOURCE_CONTINUE

    def _handle_detection_progress(self, progress: DetectionProgress) -> None:
        if progress.kind != "model_progress":
            self._detection_completed = progress.completed
        self._fp_progress.set_fraction(
            self._detection_completed / progress.total if progress.total else 0.0
        )
        self._fp_progress.set_text(
            f"{self._detection_completed} of {_count_text(progress.total, 'model')} finished"
        )
        if progress.kind == "model_started":
            self._detection_target = progress.model or ""
            self._detection_activity = "starting"
            self._update_waiting_model("fingerprints", progress.model, f"Running · {self._detection_activity}")
            self._set_detection_status()
        elif progress.kind == "model_progress":
            message = progress.message.strip()
            match = re.match(r"^Round (\d+)/(\d+):", message)
            activity = f"round {match.group(1)} of {match.group(2)}" if match else message.lower()
            self._detection_activity = activity
            self._update_waiting_model("fingerprints", progress.model, f"Running · {activity}")
            self._set_detection_status()
        elif progress.kind == "model_finished":
            result = progress.result
            if result is not None:
                self._detection_results.append(result)
                self._rebuild_fingerprints()
                activity = self._rounds_ranked_text(result)
                if result.error or result.cancelled or result.error_texts:
                    causes = _plain_detection_status(result)
                    if causes:
                        activity += f" · {causes[0]}"
                self._detection_target = result.model
                self._detection_activity = activity
                outcome, _ = self._fingerprint_outcome(result)
                self._update_waiting_model("fingerprints", result.model, outcome)
                self._set_detection_status()
        elif progress.kind == "queue_done":
            self._queue_active = False
            self._fingerprint_session = None
            self._finish_waiting_queue("fingerprints", progress.reason)
            self._update_controls()
            if progress.reason == "stopped":
                message = "Stopped. Completed results are kept below."
            elif progress.reason == "error":
                message = (
                    "Detection failed. Completed evidence is kept below; review What went wrong, "
                    "then choose Replace results and run."
                )
            else:
                message = f"Finished: {_count_text(progress.completed, 'model')}."
                errors = sum(
                    1 for state in self._waiting_states["fingerprints"].values()
                    if state.startswith("Finished with errors")
                )
                if errors:
                    message = (f"Finished: {_count_text(progress.completed, 'model')} · "
                               f"{errors} finished with errors.")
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
            detection_stall_timeout_s=self._detection_stall_spin.get_value_as_int(),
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
        self._saved_models = config.selected_models
        self._restoring_config = True
        messages: list[str] = []
        try:
            profiles, warning = load_profiles()
        except OSError as exc:
            profiles = []
            warning = None
            messages.append(f"Could not load saved connections: {exc}")

        if not profiles:
            profiles = [new_profile()]
            try:
                save_profiles(profiles)
            except OSError as exc:
                messages.append(f"Could not save connection: {exc}")
        if warning:
            messages.append(warning)

        self._profiles = profiles
        selected = next(
            (profile for profile in profiles if profile.id == config.profile_id), None
        )
        if selected is None:
            selected = profiles[0]
            self._restored_note = (
                "Last configuration restored; the saved connection no longer exists."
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
        self._detection_stall_spin.set_value(config.detection_stall_timeout_s)
        self._set_connection_status("\n".join(messages))
        self._show_key_status()
        self._show_setup_step(self._default_setup_step())

        self._restoring_config = False
        threading.Thread(target=self._load_keys_worker, daemon=True).start()

    def _profile_display_names(self) -> list[str]:
        groups: dict[str, list[str]] = {}
        for profile in self._profiles:
            groups.setdefault(_profile_display_name(profile), []).append(_safe_endpoint(profile.base_url))
        ordinals: dict[tuple[str, str], int] = {}
        names = []
        for profile in self._profiles:
            display = _profile_display_name(profile)
            label = display
            endpoints = groups[display]
            if len(endpoints) > 1:
                safe = _safe_endpoint(profile.base_url)
                endpoint = urllib.parse.urlsplit(safe)
                label += f" — {endpoint.netloc}{endpoint.path}"
                if endpoints.count(safe) > 1:
                    key = (display, safe)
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
            self._profile_dropdown.set_tooltip_text(_profile_tooltip(profile))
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
        self._profile_dropdown.set_tooltip_text(_profile_tooltip(profile) if profile else None)
        self._show_key_status()
        self._update_controls()
        self._sync_connection_readiness(restoring=True)

    def _set_connection_status(self, text: str) -> None:
        self._connection_status.set_text(text)
        self._connection_status.set_visible(bool(text))
        if text:
            self._expand_connection()

    def _has_connection_content(self) -> bool:
        profile = self._current_profile
        if profile is None:
            return False
        if len(self._profiles) > 1:
            return True
        return bool(
            profile.name.strip()
            or profile.base_url.strip()
            or self._effective_key().strip()
            or self._name_entry.get_text().strip()
            or self._base_entry.get_text().strip()
        )

    def _connection_needs_attention(self) -> bool:
        return (
            validate_base_url(self._base_entry.get_text().strip()) is not None
            or bool(self._connection_status.get_text())
            or (self._keys_loaded and self._test_type_value() == "fingerprints" and not self._effective_key())
        )

    def _default_setup_step(self) -> str:
        if self._connection_needs_attention():
            return "connection"
        if not self._checked_models():
            return "models"
        return "start"

    def _sync_connection_readiness(self, *, restoring: bool = False) -> None:
        if self._connection_needs_attention():
            self._expand_connection()
        elif restoring:
            self._show_setup_step("start" if self._checked_models() else "models")

    def _show_setup_step(self, step_key: str) -> None:
        self._updating_setup_steps = True
        try:
            for key, expander in (
                ("connection", self._connection_expander),
                ("models", self._models_expander),
                ("start", self._start_expander),
            ):
                expander.set_expanded(key == step_key)
            self._setup_step = step_key
        finally:
            self._updating_setup_steps = False
        self._refresh_setup_step_summaries()

    def _on_setup_step_expanded(self, step_key: str, expander: Gtk.Expander, _pspec: Any) -> None:
        if self._updating_setup_steps:
            return
        if not expander.get_expanded():
            self._refresh_setup_step_summaries()
            return
        if step_key != self._setup_step:
            self._fetch_focus_hint = False
            self._stop_watching_models_adjustment()
            self._show_setup_step(step_key)
        else:
            self._refresh_setup_step_summaries()

    def _expand_connection(self) -> None:
        self._fetch_focus_hint = False
        self._stop_watching_models_adjustment()
        self._show_setup_step("connection")

    def _on_connection_field_changed(self, entry: Gtk.Widget) -> None:
        if entry is self._base_entry and not self._loading_profile_fields:
            self._expand_connection()
        if entry is self._base_entry:
            current = self._connection_status.get_text()
            if current in (URL_REQUIRED_ERROR, URL_INVALID_ERROR):
                self._set_connection_status(
                    validate_base_url(self._base_entry.get_text().strip()) or ""
                )
        self._show_key_status()
        if not self._loading_profile_fields:
            self._sync_connection_readiness()

    def _refresh_connection_summary(self) -> None:
        key = self._effective_key()
        endpoint = _safe_endpoint(self._base_entry.get_text())
        parts = [endpoint] if endpoint else []
        if self._protocol_value() != CHAT_COMPLETIONS:
            parts.append(self._protocol_label())
        profile = self._current_profile
        if profile is not None and len(self._profiles) > 1:
            parts.insert(0, profile.name)
        if not self._connection_expander.get_expanded():
            parts.append(self._key_status.get_text())
        text = " · ".join(parts)
        if key:
            text = text.replace(key, "[redacted]")
        self._connection_summary.set_text(text)
        self._connection_summary.set_tooltip_text(text)
        self._connection_summary.update_property([Gtk.AccessibleProperty.DESCRIPTION], [text])
        self._connection_expander.update_property([Gtk.AccessibleProperty.DESCRIPTION], [text])
        self._refresh_setup_step_summaries(refresh_connection=False)

    def _library_summary_text(self) -> str:
        if self._bank_update_active:
            return "library updating"
        if self._bank_check_active:
            return "library checking"
        if "is available" in self._bank_status_message:
            return "library update available"
        if "is current" in self._bank_status_message:
            return "library current"
        if detector_problem() is not None:
            return "library unavailable"
        if self._bank_installed is not None:
            return f"library {_count_text(self._bank_installed.models, 'model')}"
        return "library loading"

    def _models_summary_text(self) -> str:
        if not self._models_fetched:
            return "Not loaded"
        if not self._model_rows:
            return "No models available"
        checked = self._checked_models()
        if not checked:
            return "No models selected"
        return f"{_count_text(len(checked), 'model')} selected"

    def _test_settings_summary_text(self) -> str:
        if self._test_type_value() == "fingerprints":
            rounds = self._rounds_spin.get_value_as_int()
            timeout = self._detection_timeout_spin.get_value_as_int()
            return f"{_count_text(rounds, 'round')} · Response wait limit: {timeout} s · {self._library_summary_text()}"
        runs = self._runs_spin.get_value_as_int()
        prompt = self._view_text(self._prompt_view).strip()
        prompt_kind = (
            "no prompt yet" if not prompt else
            "default prompt" if prompt == DEFAULT_PROMPT else
            "custom prompt"
        )
        return f"{_count_text(runs, 'run')} · {prompt_kind}"

    def _refresh_setup_step_summaries(self, *, refresh_connection: bool = True) -> None:
        if not hasattr(self, "_connection_summary"):
            return
        if refresh_connection:
            self._refresh_connection_summary()
        connection_text = self._connection_summary.get_text()
        self._connection_summary.set_visible(not self._connection_expander.get_expanded())
        self._connection_summary.set_tooltip_text(connection_text)
        self._connection_expander.update_property([Gtk.AccessibleProperty.DESCRIPTION], [connection_text])

        models_text = self._models_summary_text()
        self._models_summary.set_text(models_text)
        self._models_summary.set_tooltip_text(models_text)
        self._models_summary.set_visible(not self._models_expander.get_expanded())
        self._models_summary.update_property([Gtk.AccessibleProperty.DESCRIPTION], [models_text])
        self._models_expander.update_property([Gtk.AccessibleProperty.DESCRIPTION], [models_text])

        settings_text = self._test_settings_summary_text()
        start_text = f"{dict(TEST_OPTIONS)[self._test_type_value()]} · {settings_text}"
        self._start_step_summary.set_text(start_text)
        self._start_step_summary.set_tooltip_text(start_text)
        self._start_step_summary.set_visible(not self._start_expander.get_expanded())
        self._start_step_summary.update_property([Gtk.AccessibleProperty.DESCRIPTION], [start_text])
        self._start_expander.update_property([Gtk.AccessibleProperty.DESCRIPTION], [start_text])

    def _refresh_profile_caption(self) -> None:
        text = "Settings save automatically and are restored at startup; results last only until you close the app."
        if self._restored_note:
            text += " " + self._restored_note
        self._profile_caption.set_text(text)

    def _show_key_status(self) -> None:
        typed = self._key_entry.get_text().strip()
        profile = self._current_profile
        stored = profile is not None and bool(self._keys.get(profile.id))
        self._key_entry.set_property("placeholder-text", "")
        self._key_entry.set_tooltip_text(
            "Stored key. Enter a new key to replace it." if stored else None
        )
        if self._key_warning:
            status = "Keyring unavailable; keys are kept for this session only."
        elif typed:
            status = "Key entered. It will be saved when you leave this field."
        elif profile is not None and self._keys.get(profile.id):
            status = "Key stored securely."
        else:
            status = "No saved key."
        if self._test_type_value() == "fingerprints" and not self._effective_key():
            status += " Required for fingerprint detection."
        self._key_status.set_text(status)
        self._forget_button.set_visible(bool(self._effective_key()))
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
            self._profile_dropdown.set_tooltip_text(_profile_tooltip(profile))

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
            try:
                hostname = urllib.parse.urlparse(self._base_entry.get_text().strip()).hostname
            except ValueError:
                hostname = None
            name = hostname or ""
            if name:
                self._name_entry.set_text(name)
        profile.name = name
        profile.base_url = self._base_entry.get_text().strip()
        profile.protocol = self._protocol_value()
        self._sync_dropdown_name()

        try:
            save_profiles(self._profiles)
        except OSError as exc:
            self._set_connection_status(f"Could not save connection: {exc}")
            return False
        self._set_connection_status("")
        if self._restored_note:
            self._restored_note = ""
            self._refresh_profile_caption()

        key = self._key_entry.get_text().strip()
        if key:
            profile_id = profile.id
            label = f"LLM Model Tester: {_profile_display_name(profile)}"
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
            self._set_connection_status(f"Could not save connection: {exc}")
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
        dialog.set_message(f'Delete saved connection "{_profile_display_name(profile)}"?')
        detail = "This removes the saved connection and its stored API key."
        if len(self._profiles) == 1:
            detail += " A new empty connection will replace it."
        dialog.set_detail(detail)
        dialog.set_buttons(["Cancel", "Delete connection"])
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
            self._set_connection_status(f"Could not save connection: {exc}")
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
                fallback_error = f"Could not save connection: {exc}"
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
        dialog = Gtk.AlertDialog()
        dialog.set_message("Forget API key?")
        dialog.set_detail(
            "The key will be removed from this connection. "
            "You will need to enter it again to use it."
        )
        dialog.set_buttons(["Cancel", "Forget key"])
        dialog.set_cancel_button(0)
        dialog.set_default_button(0)
        dialog.choose(self, None, self._on_forget_key_choice)

    def _on_forget_key_choice(self, dialog: Gtk.AlertDialog, result: Any) -> None:
        try:
            choice = dialog.choose_finish(result)
        except GLib.Error:
            return
        if choice != 1:
            return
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
        if (self._bank_update_active or self._bank_close_pending or self._queue_active
                or self._replacement_pending or self._fetching or self._close_review_dialog is not None):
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
        self._fetch_spinner.set_visible(True)
        self._fetch_spinner.start()
        self._fetch_button.set_label("Fetching…")
        self._clear_models_error_details()
        self._models_status.set_text("Fetching models…")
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
        self._fetch_spinner.stop()
        self._fetch_spinner.set_visible(False)
        self._fetch_button.set_label("_Fetch models")
        message = "Model fetch cancelled. Existing models are unchanged."
        self._clear_models_error_details()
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
                checkbox.update_property([Gtk.AccessibleProperty.DESCRIPTION], [model])
                row.update_property([Gtk.AccessibleProperty.LABEL], [model])
                checkbox.connect("toggled", self._on_model_toggled)
                checkbox.set_active(model in wanted)
                line = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
                line.set_margin_end(10)
                line.append(checkbox)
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
            text = "No models match this filter."
        self._models_placeholder_label.set_text(text)
        self._models_placeholder.set_visible(not visible)
        self._clear_filter_button.set_visible(
            not visible and bool(self._search.get_text().strip())
        )
        self._update_models_scroll_height()
        self._update_model_count()
        self._update_controls()

    def _update_models_scroll_height(self) -> None:
        visible_rows = [row for row in self._model_rows if row.get_visible()]
        if not visible_rows:
            height = 96
        else:
            measured = visible_rows[0].measure(Gtk.Orientation.VERTICAL, -1)[1]
            row_height = measured if measured > 0 else 28
            height = max(96, min(280, row_height * len(visible_rows) + 4))
        if self._models_scroll.get_min_content_height() != height:
            self._models_scroll.set_min_content_height(height)

    def _on_clear_filter(self, _button: Gtk.Button) -> None:
        self._search.set_text("")
        self._apply_model_filter()
        self._search.grab_focus()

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
            self._selected_expander.set_expanded(False)
            self._selected_expander.set_visible(False)
            self._selected_list.set_text("")
            return
        visible = {row.model_name for row in self._model_rows if row.get_visible()}
        checked = self._checked_models()
        hidden = sum(1 for model in checked if model not in visible)
        self._models_count.set_text(_scope_count_text(len(visible), len(checked), hidden))
        if not checked:
            self._selected_expander.set_expanded(False)
        self._selected_expander.set_visible(bool(checked))
        self._selected_expander.set_label(f"Revie_w selected models ({len(checked)})")
        self._selected_list.set_text("\n".join(checked))
        self._refresh_setup_step_summaries()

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
        if self._bank_update_active:
            return "Updating the fingerprint library. Wait for it to finish, then start detection."
        if self._bank_close_pending:
            return "Waiting for fingerprint library work to stop before closing…"
        if not self._keys_loaded:
            return "Checking saved API keys…"
        if self._fetching:
            return "Fetching models…"
        if self._queue_active:
            return "A test is running. Stop it or wait for it to finish."
        error = validate_base_url(self._base_entry.get_text())
        if error:
            return error
        if self._test_type_value() == "fingerprints" and not self._effective_key():
            return "Enter an API key for fingerprint detection."
        if not self._checked_models():
            return "Select at least one model in Models." if self._model_rows else "Fetch models, then select at least one."
        if self._test_type_value() == "fingerprints":
            return detector_problem()
        buffer = self._prompt_view.get_buffer()
        if not buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True).strip():
            return "Enter a prompt to start."
        return None

    def _focus_requirement(self) -> None:
        self._fetch_focus_hint = False
        self._stop_watching_models_adjustment()
        requirement = self._start_requirement()
        if validate_base_url(self._base_entry.get_text()):
            self._set_connection_status(requirement or "")
            self._base_entry.grab_focus()
            if requirement:
                self._announce_status(requirement)
            return
        if self._test_type_value() == "fingerprints" and not self._effective_key():
            self._show_setup_step("connection")
            self._key_entry.grab_focus()
            if requirement:
                self._announce_status(requirement)
            return
        if not self._checked_models():
            self._clear_models_error_details()
            self._models_status.set_text(requirement or "")
            self._show_setup_step("models")
            self._focus_models()
            if requirement:
                self._announce_status(requirement)
            return
        prompt = self._view_text(self._prompt_view).strip()
        if (requirement and self._test_type_value() == "latency" and not prompt):
            self._show_setup_step("start")
            self._prompt_view.grab_focus()
            self._announce_status(requirement)
            return
        self._show_setup_step("start")
        self._start_button.grab_focus()
        if requirement:
            self._announce_status(requirement)

    def _current_test_settings(self, mode: str) -> tuple[tuple[str, str | int | float | bool], ...]:
        protocol = self._protocol_value()
        if mode == "latency":
            return (("Protocol", self._protocol_label()), ("Prompt", self._view_text(self._prompt_view).strip()),
                    ("Runs per model", self._runs_spin.get_value_as_int()),
                    ("Max reply length (tokens)", self._max_tokens_spin.get_value_as_int()),
                    ("Stop if no data arrives (s)", float(self._stall_spin.get_value())),
                    ("Maximum time per run (s)", float(self._duration_spin.get_value())),
                    ("Ask for reported token counts", True if protocol == RESPONSES else self._usage_check.get_active()))
        return (("Protocol", self._protocol_label()), ("Rounds", self._rounds_spin.get_value_as_int()),
                ("Response wait limit (s)", self._detection_timeout_spin.get_value_as_int()),
                ("Stop if no data arrives (s)", self._detection_stall_spin.get_value_as_int()),
                ("Samples per round", 3), ("Parallel responses", 1), ("Update check", False))

    def _on_start(self, _button: Gtk.Button) -> None:
        if (self._bank_update_active or self._bank_close_pending or self._queue_active
                or self._replacement_pending or self._close_review_dialog is not None):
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
        if self._bank_update_active or self._bank_close_pending or self._close_review_dialog is not None:
            return
        workflow = {"fingerprints": "fingerprint", "latency": "speed"}[mode]
        task = {"fingerprints": "fingerprint detection", "latency": "speed comparison"}[mode]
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
        dialog.trigger = trigger
        dialog.return_page = ({"latency": "results", "fingerprints": "fingerprints"}[mode]
                              if trigger is self._result_actions[mode][0] else "setup")
        dialog.mode = mode
        dialog.scope = self._discovery_scope()
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for side in ("top", "bottom", "start", "end"):
            getattr(outer, f"set_margin_{side}")(16)
        dialog.heading = self._section_label(f"Replace the {workflow} results from this session?")
        dialog.heading.set_wrap(True)
        dialog.warning = self._caption(f"Starting another {task} clears these results. They cannot be recovered.")
        outer.append(dialog.heading)
        outer.append(dialog.warning)
        scroll = Gtk.ScrolledWindow(vexpand=True)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        fields = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        fields.set_margin_top(4)
        fields.set_margin_bottom(4)
        scroll.set_child(fields)
        outer.append(scroll)
        settings = self._current_test_settings(mode)
        snapshot = self._snapshots[mode]
        current = {"Connection": self._name_entry.get_text(), "Endpoint": _safe_endpoint(self._base_entry.get_text()),
                   "Models": ", ".join(self._checked_models()), **dict(settings)}
        original = ({"Connection": snapshot.profile_name, "Endpoint": _safe_endpoint(snapshot.endpoint),
                     "Models": ", ".join(snapshot.models), **dict(snapshot.settings)} if snapshot else None)
        prompts = tuple((name, value) for name, value in settings if name == "Prompt")
        hidden = {name for name, _ in prompts}
        changes: list[tuple[str, str, str]] = []
        review = "Original settings unavailable for these results. Current setup is shown below."
        if original is not None:
            changed = [name for name in dict.fromkeys((*original, *current))
                       if name not in original or name not in current or original[name] != current[name]]
            for name in changed:
                before, after = original.get(name, "Not recorded"), current.get(name, "Not included")
                long_value = (name in hidden
                              or any("\n" in str(value) or len(str(value)) > 100 for value in (before, after)))
                changes.append((name, "Changed" if long_value else _format_setting_value(before),
                                "Changed — see complete current and original settings below." if long_value else _format_setting_value(after)))
            review = "" if changes else "Setup matches the original test."
        preview_labels: list[Gtk.Label] = []
        if changes:
            fields.append(self._section_label("Changes from the original test"))
            dialog.current_preview = Gtk.Grid(column_spacing=16, row_spacing=12)
            dialog.current_preview.set_margin_top(4)
            dialog.current_preview.set_margin_bottom(4)
            for row_index, values in enumerate((("Setting", "Original", "Current"), *changes)):
                for column, value in enumerate(values):
                    label = self._caption(safe(value))
                    label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
                    label.set_width_chars(1)
                    label.set_hexpand(True)
                    label.set_selectable(row_index > 0 and values[0] not in hidden)
                    if label.get_selectable():
                        preview_labels.append(label)
                        label.select_region(0, 0)
                    if row_index == 0:
                        label.add_css_class("heading")
                    dialog.current_preview.attach(label, column, row_index, 1, 1)
            fields.append(dialog.current_preview)
        else:
            dialog.current_preview = self._caption(safe(review))
            dialog.current_preview.set_wrap(True)
            dialog.current_preview.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            dialog.current_preview.set_hexpand(True)
            dialog.current_preview.set_margin_top(4)
            dialog.current_preview.set_margin_bottom(4)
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
        natural = outer.measure(Gtk.Orientation.VERTICAL, 680)[0]
        dialog.set_default_size(680, min(600, max(320, natural)))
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
        for label in preview_labels:
            label.select_region(0, 0)

        def clear_preview_selection() -> bool:
            if self._replacement_dialog is not dialog:
                return GLib.SOURCE_REMOVE
            for label in preview_labels:
                if label.get_parent() is not None:
                    label.select_region(0, 0)
            return GLib.SOURCE_REMOVE

        GLib.idle_add(clear_preview_selection)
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
        if (self._bank_update_active or self._bank_close_pending or self._queue_active
                or self._replacement_pending or self._close_review_dialog is not None
                or not self._commit_current_profile()):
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
        self._fp_progress.set_text(f"0 of {_count_text(len(models), 'model')} finished")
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
            stall_timeout_s=self._detection_stall_spin.get_value_as_int(),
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
            self._run_status.set_text("Stopping after the current chunk…")
        self._stop_button.set_sensitive(False)

    def _speed_run_counts(self, summary: ModelSummary) -> tuple[int, int, int]:
        snapshot = self._snapshots["latency"]
        planned = next((int(value) for name, value in snapshot.settings if name == "Runs per model"), self._speed_runs) if snapshot else self._speed_runs
        failed = sum(record.result.status not in ("ok", "cancelled") for record in self._records if record.model == summary.model)
        return planned, failed, max(0, planned - summary.attempted)

    def _fastest_starter(self, summaries: Sequence[ModelSummary]) -> ModelSummary | None:
        starters = [summary for summary in summaries if summary.ok > 0 and summary.ttft_ms is not None]
        return min(starters, key=lambda summary: summary.ttft_ms if summary.ttft_ms is not None else 0.0, default=None)

    def _fastest_finisher(self, summaries: Sequence[ModelSummary]) -> ModelSummary | None:
        finishers = [summary for summary in summaries if summary.ok > 0 and summary.total_ms is not None]
        return min(finishers, key=lambda summary: summary.total_ms if summary.total_ms is not None else 0.0, default=None)

    def _speed_overview_text(self, summaries: Sequence[ModelSummary]) -> str:
        starter = self._fastest_starter(summaries)
        finisher = self._fastest_finisher(summaries)
        lines = []
        if starter is not None:
            lines.append(f"Fastest to start: {starter.model} ({_plain_seconds(starter.ttft_ms, 2)}).")
        if finisher is not None:
            lines.append(f"Fastest to finish: {finisher.model} ({_plain_seconds(finisher.total_ms, 1)}).")
        if not lines:
            lines.append("No model finished successfully.")
        if any(summary.attempted > 0 for summary in summaries):
            attention = []
            for summary in summaries:
                planned, failed, not_run = self._speed_run_counts(summary)
                planned = max(planned, summary.attempted)
                stopped = max(0, summary.attempted - summary.ok - failed)
                if planned > 0 and summary.ok == planned and failed == 0 and stopped == 0:
                    continue
                attention.append(f"{summary.model} — {_speed_run_breakdown(summary, planned, failed, not_run)}")
            if attention:
                lines.append("Needs attention: " + "; ".join(attention) + ".")
        return "\n".join(lines)

    def _make_result_row(
        self, summary: ModelSummary, *, is_fastest: bool = False, is_starter: bool = False
    ) -> Gtk.ListBoxRow:
        row = Gtk.ListBoxRow()
        row.model_name = summary.model
        row.summary = summary
        grid = Gtk.Grid(column_spacing=8)
        grid.set_margin_start(6)
        grid.set_margin_end(6)
        planned, failed, not_run = self._speed_run_counts(summary)
        runs = _speed_runs_text(summary, planned, failed, not_run)
        runs_detail = _sentence_text(_speed_run_breakdown(summary, planned, failed, not_run))
        effective_planned = max(planned, summary.attempted)
        stopped = max(0, summary.attempted - summary.ok - failed)
        starts = _plain_seconds(summary.ttft_ms, 2)
        total = _plain_seconds(summary.total_ms, 1)
        speed = _plain_tps(summary.tps)
        time_unavailable = "Not available because no runs succeeded."
        values = (summary.model, runs, starts, total, speed)
        for column, value in enumerate(values):
            label = Gtk.Label(label=value, xalign=0 if column == 0 else 1)
            width = COLUMNS[column][1]
            if width:
                label.set_width_chars(width)
            if column == 1:
                label.set_wrap(True)
                label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
                label.set_max_width_chars(width)
                label.set_tooltip_text(runs_detail)
            if column == 0:
                label.set_hexpand(True)
                label.set_ellipsize(Pango.EllipsizeMode.END)
                label.set_width_chars(18)
                label.set_max_width_chars(18)
                label.set_tooltip_text(summary.model)
            elif column in (2, 3) and (summary.ttft_ms if column == 2 else summary.total_ms) is None:
                label.set_tooltip_text(time_unavailable)
            elif column == 4:
                if summary.tps is not None:
                    label.set_tooltip_text(
                        f"{_format_tps(summary.tps)} tokens/s — typical pieces of text counted by the "
                        "service per second. Higher is faster."
                    )
                elif summary.ok == 0:
                    label.set_tooltip_text(time_unavailable)
                else:
                    label.set_tooltip_text(
                        "Not available because the service did not report how much text it counted."
                    )
            if column == 2 and is_starter:
                label.add_css_class("heading")
                label.set_tooltip_text("Fastest starter: lowest typical time to start answering among models with successful runs.")
            if column == 3 and is_fastest:
                label.add_css_class("heading")
                label.set_tooltip_text("Fastest finisher: lowest typical total time among models with successful runs.")
            grid.attach(label, column, 0, 1, 1)
        row.set_child(grid)
        accessible = (
            f"Model: {summary.model}; Run results: {runs}; "
            f"Starts answering: {starts} (lower is faster); "
            f"Total time: {total} (lower is faster); "
            f"Answer speed: {speed} (higher is faster); "
            f"Successful runs: {summary.ok} of {effective_planned} planned; "
            f"Attempted: {summary.attempted}; Failed: {failed}; Stopped: {stopped}; Not run: {not_run}"
            + ("; Fastest starter" if is_starter else "")
            + ("; Fastest finisher" if is_fastest else "")
        )
        row.update_property([Gtk.AccessibleProperty.LABEL], [accessible])
        return row

    def _rebuild_results(self) -> None:
        previous = self._selected_model
        child = self._results_list.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            self._results_list.remove(child)
            child = next_child
        self._result_rows = {}
        summaries = summarize(self._records, self._selected_models)
        fastest = self._fastest_finisher(summaries)
        fastest_starter = self._fastest_starter(summaries)
        for summary in summaries:
            row = self._make_result_row(
                summary, is_fastest=summary is fastest, is_starter=summary is fastest_starter
            )
            self._result_rows[summary.model] = row
            self._results_list.append(row)
        self._speed_overview.set_text(
            self._speed_overview_text(summaries) if self._result_rows else ""
        )
        active = self._queue_active and self._test_type_value() == "latency"
        self._show_result_state("latency", bool(self._records), active)
        if not self._result_rows:
            self._selected_model = None
            self._detail_label.set_text("")
            self._speed_run_details.set_expanded(False)
            self._speed_run_details.set_visible(False)
            self._speed_technical_label.set_text("")
            self._speed_finding_heading.set_text("")
            self._speed_interpretation.set_text("")
            self._speed_detail_expander.get_label_widget().set_text("Model details")
            self._speed_detail_expander.set_expanded(False)
            self._speed_detail_expander.set_visible(False)
            self._fit_result_panes("latency")
            return
        self._speed_detail_expander.set_visible(True)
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
            self._speed_detail_expander.get_label_widget().set_text("Model details")
            return
        self._selected_model = row.model_name
        self._render_detail(row.model_name)

    def _speed_recovery(self, records: list[RunRecord]) -> str:
        statuses = {record.result.http_status for record in records if record.result.http_status is not None}
        if statuses & {401, 403}:
            return ("Next: the service rejected the API key or its permissions. "
                    "Check the key and access in Setup, then choose Replace results and run.")
        if 429 in statuses:
            return "Next: the service is limiting requests. Wait, then choose Replace results and run."
        if any(status >= 500 for status in statuses):
            return ("Next: the service reported a server error. Retry later; if it keeps failing, "
                    "check the connection, then choose Replace results and run.")
        if 404 in statuses:
            return ("Next: the service did not find the request path. Check the Base URL and "
                    "Protocol in Setup, then choose Replace results and run.")
        if 400 in statuses:
            return ("Next: the service rejected the request. Review Protocol and the test "
                    "settings in Setup, then choose Replace results and run.")
        return ("Next: the request failed before a response arrived. Check the connection address and "
                "network, review the errors in Advanced details, then choose Replace results and run.")

    def _render_detail(self, model: str) -> None:
        row = self._result_rows.get(model)
        summary = row.summary if row is not None else None
        records = [item for item in self._records if item.model == model]
        technical: list[str] = []
        self._speed_finding_heading.set_text(model if summary is not None else "")
        self._speed_detail_expander.get_label_widget().set_text(
            f"Details for {model}" if summary is not None else "Model details"
        )
        interpretation = ""
        if summary is not None:
            planned, failed, not_run = self._speed_run_counts(summary)
            planned = max(planned, summary.attempted)
            if not summary.attempted:
                interpretation = f"No runs have finished yet. {_count_text(planned, 'run')} planned."
            elif not summary.ok:
                lead = _sentence_text(_speed_run_breakdown(summary, planned, failed, not_run))
                interpretation = lead + " " + self._speed_recovery(records)
            else:
                lead = _sentence_text(_speed_run_breakdown(summary, planned, failed, not_run))
                start_text = "unavailable" if summary.ttft_ms is None else _plain_seconds(summary.ttft_ms, 2)
                total_text = "unavailable" if summary.total_ms is None else _plain_seconds(summary.total_ms, 1)
                speed_text = "unavailable" if summary.tps is None else _plain_tps(summary.tps)
                interpretation = (
                    f"{lead} Typical start: {start_text}; total time: {total_text}; "
                    f"answer speed: {speed_text}. Speed does not measure answer quality."
                )
            interpretation += self._responses_retry_hint(
                "latency",
                statuses={record.result.http_status for record in records
                          if record.result.http_status is not None},
                errors=[record.result.error for record in records if record.result.error],
            )
            technical.append(
                f"Model: {model} — {summary.ok}/{summary.attempted} ok | "
                f"First byte {_format_ms(summary.first_byte_ms)} ms | "
                f"Time to first text {_format_ms(summary.ttft_ms)} ms | "
                f"Total {_format_seconds(summary.total_ms)} s | "
                f"Tokens/s {_format_tps(summary.tps)} | "
                f"Stream-gap p95 {_format_ms(summary.gap_p95_ms)} ms | "
                f"Tokens {_format_tokens(summary.tokens)}"
            )
        self._speed_interpretation.set_text(interpretation)

        entries: list[tuple[int, str]] = []
        failure_groups: dict[str, tuple[list[int], list[float | None]]] = {}
        stopped_indices: list[int] = []
        stopped_times: list[float | None] = []
        for record in records:
            result = record.result
            if result.status == "ok":
                start = ("start time unavailable" if result.ttft_ms is None
                         else f"started answering after {_plain_seconds(result.ttft_ms, 2)}")
                finish = ("finish time unavailable" if result.total_ms is None
                          else f"finished in {_plain_seconds(result.total_ms, 1)}")
                entries.append((record.run_index, f"Run {record.run_index}: worked — {start}; {finish}."))
            elif result.status == "cancelled":
                stopped_indices.append(record.run_index)
                stopped_times.append(result.total_ms)
            else:
                reason = _plain_speed_failure(result)
                indices, times = failure_groups.setdefault(reason, ([], []))
                indices.append(record.run_index)
                times.append(result.total_ms)

        def duration_sentence(times: Sequence[float | None], *, single: bool) -> str:
            seconds = [_plain_seconds(value, 1) for value in times]
            if single:
                return f"Took {seconds[0]}."
            if len(set(seconds)) == 1:
                return f"Each took {seconds[0]}."
            return "Times: " + ", ".join(seconds) + "."

        for reason, (indices, times) in failure_groups.items():
            run_text = _run_number_text(indices)
            if len(indices) == 1:
                line = f"{run_text}: failed — {reason}. {duration_sentence(times, single=True)}"
            else:
                line = f"{run_text} failed — {reason}. {duration_sentence(times, single=False)}"
            entries.append((min(indices), line))
        if stopped_indices:
            run_text = _run_number_text(stopped_indices)
            if len(stopped_indices) == 1:
                line = f"{run_text}: stopped before finishing. {duration_sentence(stopped_times, single=True)}"
            else:
                line = f"{run_text} stopped before finishing. {duration_sentence(stopped_times, single=False)}"
            entries.append((min(stopped_indices), line))
        entries.sort(key=lambda entry: entry[0])
        lines = [line for _, line in entries]
        for record in records:
            result = record.result
            technical.append("")
            technical.append(
                f"Run {record.run_index}: {_human_run_status(result.status)} "
                f"(HTTP {result.http_status if result.http_status is not None else DASH})"
            )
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
                technical.append(f"reasoning: {result.reasoning}")
            if result.content:
                technical.append(f"response: {result.content}")
            if result.error:
                technical.append(f"error: {result.error}")
        self._detail_label.set_text("\n".join(lines))
        if lines:
            self._speed_run_details.set_visible(True)
        else:
            self._speed_run_details.set_expanded(False)
            self._speed_run_details.set_visible(False)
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

    def _clear_models_error_details(self) -> None:
        self._models_error_details.set_expanded(False)
        self._models_error_details.set_visible(False)
        self._models_error_detail_label.set_text("")

    def _finish_model_fetch(self, scope: tuple[str, str, str]) -> bool:
        self._fetching = False
        self._fetch_focus_hint = False
        self._stop_watching_models_adjustment()
        self._fetch_spinner.stop()
        self._fetch_spinner.set_visible(False)
        self._fetch_button.set_label("_Fetch models")
        self._update_controls()
        if scope != self._discovery_scope():
            self._expand_connection()
            self._clear_models_error_details()
            self._models_status.set_text("The connection changed. Fetch models again.")
            return False
        return True

    def _handle_models_ok(self, models: list[DiscoveredModel], scope: tuple[str, str, str]) -> None:
        if not self._finish_model_fetch(scope):
            return
        self._clear_models_error_details()
        self._models_fetched_count = len(models)
        self._rebuild_models([model.id for model in models])
        self._fetch_focus_hint = bool(models)
        if models:
            attention = self._connection_needs_attention()
            if attention:
                self._show_setup_step("connection")
            else:
                self._show_setup_step("models")
            self._refresh_connection_summary()
            message = f"{_count_text(len(models), 'model')} found."
            self._models_status.set_text(message)
            if self._fetch_focus_hint:
                focus_message = (
                    f"{_count_text(len(models), 'model')} found. "
                    "Focus moved to the first model; press Space to toggle it."
                )
                self._announce_status(focus_message)
                if attention:
                    self._fetch_focus_hint = False
                else:
                    GLib.idle_add(self._reveal_models)
        else:
            self._fetch_focus_hint = False
            self._show_setup_step("models")
            message = "No models returned. Check the API address and API key, then try Fetch models again."
            self._models_status.set_text(message)
            self._announce_status(message)
            self._fetch_button.grab_focus()

    def _clear_fetch_focus_hint(self) -> None:
        if self._fetch_focus_hint:
            self._fetch_focus_hint = False
            self._models_status.set_text(f"{_count_text(self._models_fetched_count, 'model')} found.")

    def _handle_models_error(self, message: str, scope: tuple[str, str, str]) -> None:
        if not self._finish_model_fetch(scope):
            return
        self._show_setup_step("models")
        self._models_status.set_text(FETCH_ERROR)
        self._models_error_detail_label.set_text(message)
        self._models_error_details.set_expanded(False)
        self._models_error_details.set_visible(True)
        self._announce_status(FETCH_ERROR)
        self._fetch_button.grab_focus()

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
            if progress.reason == "stopped":
                message = "Stopped. Completed runs and partial responses are kept below."
            else:
                ok_count = sum(record.result.status == "ok" for record in self._records)
                message = (f"Finished: {ok_count} of {_count_text(len(self._records), 'run')} worked. "
                           "Select a model to review its results.")
            self._run_status.set_text(message)
            self._progress.set_visible(False)
            self._rebuild_results()
            self._announce_status(message)

    def _handle_queue_error(self, message: str) -> None:
        self._queue_active = False
        self._finish_waiting_queue("latency", "error")
        self._update_controls()
        message = f"Speed comparison failed: {message}. Completed results are kept below; try again when the connection is stable."
        self._run_status.set_text(message)
        self._progress.set_visible(False)
        self._rebuild_results()
        self._announce_status(message)

    def _cancel_bank_timer(self) -> None:
        if self._bank_check_source:
            GLib.source_remove(self._bank_check_source)
            self._bank_check_source = 0

    def _on_bank_window_removed(self, application: Gtk.Application, window: Gtk.Window) -> None:
        if window is self:
            # Gtk.Window.destroy removes the window before retained references are disposed.
            application.disconnect(self._bank_window_removed_handler)
            self._dispose_bank_update()

    def _dispose_bank_update(self, *_: Any) -> None:
        if self._bank_disposed:
            return
        self._bank_disposed = True
        self._cancel_bank_timer()
        self._bank_update_generation += 1
        if self._bank_update_session is not None:
            self._bank_update_session.stop()

    def _bank_startup_check(self) -> bool:
        self._bank_check_source = 0
        if self._bank_disposed or self._bank_close_pending or self._bank_update_active or self._bank_check_active:
            return GLib.SOURCE_REMOVE
        self._bank_update_generation += 1
        generation = self._bank_update_generation
        self._bank_check_active = True
        self._bank_update_session = FingerprintBankUpdateSession(
            lambda progress: self._events.put(("bank_progress", (generation, progress))))
        self._bank_update_session.check_only(skip_reason=detector_problem())
        self._update_controls()
        return GLib.SOURCE_REMOVE

    def _on_bank_update(self, _button: Gtk.Button) -> None:
        if (self._bank_disposed or self._bank_update_active or self._bank_check_active
                or self._bank_close_pending or self._queue_active or self._fetching
                or self._replacement_pending or self._close_review_dialog is not None
                or self._bank_current):
            return
        self._show_setup_step("start")
        self._cancel_bank_timer()
        self._bank_update_generation += 1
        generation = self._bank_update_generation
        self._bank_update_active = True
        self._bank_current = False
        self._bank_status_message = "Checking the latest fingerprint library…"
        self._bank_progress.set_visible(True)
        self._bank_progress.set_fraction(0)
        self._bank_progress.set_text(self._bank_status_message)
        self._refresh_bank_status()
        self._update_controls()
        self._bank_update_session = FingerprintBankUpdateSession(
            lambda progress: self._events.put(("bank_progress", (generation, progress))))
        self._bank_update_session.update_now()

    def _refresh_bank_status(self) -> None:
        bank = self._bank_installed
        summary = "Fingerprint library: loading…"
        version = "unknown"
        tooltip = None
        if bank is not None:
            version = bank.version or "unknown"
            summary = (
                f"Fingerprint library · Built {_bank_built_date(bank.built_at)} · "
                f"{_count_text(bank.models, 'model')}"
            )
            tooltip = f"Fingerprint library version: {version}"
        self._bank_status_label.set_text(
            summary + ("\n" + self._bank_status_message if self._bank_status_message else "")
        )
        self._bank_status_label.set_tooltip_text(tooltip)
        self._bank_technical_label.set_text(f"Fingerprint library version: {version}.")
        self._refresh_setup_step_summaries()

    def _handle_bank_progress(self, generation: int, progress: UpdateProgress) -> None:
        if self._bank_disposed or generation != self._bank_update_generation:
            return
        if not (self._bank_update_active or self._bank_check_active):
            return
        if progress.installed_version or progress.built_at or progress.models or self._bank_installed is None:
            self._bank_installed = InstalledBank(progress.installed_version, progress.built_at, progress.models)
        terminal = progress.kind in ("available", "current", "done", "failed", "cleanup_failed")
        phases = {"checking": "Checking for fingerprint library updates…",
                  "downloading": "Downloading fingerprint library…",
                  "verifying": "Verifying fingerprint library…",
                  "installing": "Installing fingerprint library…"}
        if progress.kind == "available":
            self._bank_current = False
            self._bank_status_message = (
                "A newer fingerprint library is available. "
                "Choose Update library to install it. Close other LLM Model Tester windows before updating."
            )
        elif progress.kind == "current":
            self._bank_current = True
            self._bank_status_message = "The installed fingerprint library is current."
        elif progress.kind == "done":
            self._bank_current = True
            self._bank_status_message = progress.message or (
                "Fingerprint library updated. The app is using the new library."
            )
        elif progress.kind in ("failed", "cleanup_failed"):
            self._bank_current = False
            self._bank_status_message = progress.message or "Fingerprint library update unavailable."
        else:
            self._bank_status_message = progress.message or phases.get(progress.kind, "")
        if self._bank_update_active and not terminal:
            self._bank_progress.set_text(self._bank_status_message +
                (f" {progress.percent}%" if progress.percent >= 0 else ""))
            if progress.percent >= 0:
                self._bank_progress.set_fraction(min(100, progress.percent) / 100)
            else:
                self._bank_progress.pulse()
        if terminal:
            self._bank_update_active = False
            self._bank_check_active = False
            self._bank_update_session = None
            self._bank_progress.set_visible(False)
            self._announce_status(self._bank_status_message)
        self._refresh_bank_status()
        self._update_controls()
        if terminal and self._bank_close_pending:
            self._bank_close_pending = False
            if not self._finish_close():
                self._close_accepted = True
                self.close()
                self._close_accepted = False

    def _begin_bank_close_pending(self) -> bool:
        self._cancel_bank_timer()
        if not (self._bank_update_active or self._bank_check_active):
            return False
        self._bank_close_pending = True
        if self._bank_update_session is not None:
            self._bank_update_session.stop()
        self._bank_status_message = "Waiting for fingerprint library work to stop before closing…"
        self._refresh_bank_status()
        self._update_controls()
        return True

    def _drain_events(self) -> bool:
        if self._bank_disposed:
            return GLib.SOURCE_REMOVE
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
            elif kind == "queue_error":
                self._handle_queue_error(payload)
            elif kind == "bank_progress":
                self._handle_bank_progress(*payload)
            elif kind == "queue_exit":
                if payload == self._queue_generation:
                    self._queue_active = False
                    self._update_controls()
        return GLib.SOURCE_CONTINUE

    def _on_close_request(self, _window: Gtk.Window) -> bool:
        if self._bank_close_pending:
            return True
        if self._close_accepted:
            if self._begin_bank_close_pending():
                return True
            blocked = self._finish_close()
            if blocked:
                self._close_accepted = False
            return blocked
        if self._close_review_dialog is not None:
            self._close_review_dialog.present()
            return True
        self._cancel_replacement_for_close()
        if self._queue_active or any(self._has_results(mode) for mode, _ in TEST_OPTIONS):
            self._open_close_review()
            return True
        if self._begin_bank_close_pending():
            return True
        return self._finish_close()

    def _cancel_replacement_for_close(self) -> None:
        self._replacement_pending = False
        if self._replacement_dialog is not None:
            dialog = self._replacement_dialog
            self._replacement_dialog = None
            dialog.destroy()

    def _finish_close(self) -> bool:
        self._cancel_bank_timer()
        self._bank_close_pending = False
        if self._close_committed:
            return False
        if self._bank_update_session is not None:
            self._bank_update_session.stop()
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
        self._close_committed = True
        return False

    def _refresh_close_review(self) -> None:
        dialog = self._close_review_dialog
        if dialog is None:
            return
        modes = list(dialog.copy_buttons)
        active = self._queue_active
        updating = self._bank_update_active
        heading = ("Stop the fingerprint library update and discard these results?" if updating else
                   "Stop the running test and discard these results?" if modes and active else
                   "Stop the running test and close?" if active else "Close and discard these results?")
        dialog.heading.set_text(heading)
        paragraphs = ["Your connections and settings are saved."]
        if modes:
            paragraphs.append("Results last only in this window and cannot be recovered after closing.")
        if updating:
            paragraphs.append("A fingerprint library update is running. Closing requests a stop and waits for cleanup; a commit already in progress must finish. Copying is unavailable until the update finishes.")
        elif active:
            paragraphs.extend(("A test is still running; closing stops it.",
                               "Copying is unavailable while a test runs. Choose Keep open, stop the test, then copy the report."))
        elif modes:
            paragraphs.append("Copy a report first if you need to keep the evidence; it leaves out prompts, generated text, extra service details, and keys.")
        if self._bank_check_active:
            paragraphs.append("Closing also waits for the fingerprint library update check to stop.")
        dialog.warning.set_text(" ".join(paragraphs))
        for button in dialog.copy_buttons.values():
            button.set_sensitive(not active and not updating)

    def _open_close_review(self) -> None:
        modes = [mode for mode, _ in TEST_OPTIONS if self._has_results(mode)]
        dialog = Gtk.Window(title="Close LLM Model Tester?")
        dialog.add_css_class(self._window_css_class)
        dialog.set_transient_for(self)
        dialog.set_modal(True)
        dialog.set_destroy_with_parent(True)
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for side in ("top", "bottom", "start", "end"):
            getattr(outer, f"set_margin_{side}")(12)
        dialog.heading = self._section_label("")
        dialog.heading.set_wrap(True)
        outer.append(dialog.heading)
        dialog.warning = self._caption("")
        outer.append(dialog.warning)
        dialog.feedback = self._caption("")
        dialog.copy_buttons = {}
        def copy_report(_button: Gtk.Button, mode: str) -> None:
            self._copy_result_report(mode)
            dialog.feedback.set_text(self._copy_feedback[mode].get_text())
        copy_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8, halign=Gtk.Align.START)
        for mode in modes:
            button = Gtk.Button(label="Copy fingerprint report" if mode == "fingerprints" else "Copy speed report")
            button.connect("clicked", copy_report, mode)
            dialog.copy_buttons[mode] = button
            copy_row.append(button)
        if modes:
            outer.append(copy_row)
        outer.append(dialog.feedback)
        footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8, halign=Gtk.Align.END)
        dialog.keep_button = Gtk.Button(label="Keep open")
        dialog.discard_button = Gtk.Button(label="Close and discard")
        dialog.discard_button.add_css_class("destructive-action")
        footer.append(dialog.keep_button)
        footer.append(dialog.discard_button)
        outer.append(footer)
        dialog.set_child(outer)
        natural = outer.measure(Gtk.Orientation.VERTICAL, 520)[0]
        dialog.set_default_size(520, min(420, max(240, natural)))
        dialog.set_default_widget(dialog.keep_button)
        dialog.keep_button.connect("clicked", lambda *_: self._finish_close_review(dialog, False))
        dialog.discard_button.connect("clicked", lambda *_: self._finish_close_review(dialog, True))
        dialog.connect("close-request", lambda *_: (self._finish_close_review(dialog, False), True)[1])
        escape = Gtk.ShortcutController()
        escape.add_shortcut(Gtk.Shortcut.new(Gtk.ShortcutTrigger.parse_string("Escape"),
            Gtk.CallbackAction.new(lambda *_: (self._finish_close_review(dialog, False), True)[1])))
        dialog.add_controller(escape)
        self._close_review_dialog = dialog
        self._update_controls()
        dialog.present()
        dialog.keep_button.grab_focus()

    def _finish_close_review(self, dialog: Gtk.Window, accepted: bool) -> None:
        if dialog is not self._close_review_dialog:
            return
        self._close_review_dialog = None
        dialog.destroy()
        if accepted:
            if self._begin_bank_close_pending():
                return
            self._close_accepted = True
            self.close()
            self._close_accepted = False
        self._update_controls()

    def _update_controls(self) -> None:
        busy = (self._bank_update_active or self._bank_close_pending or self._queue_active
                or self._replacement_pending or self._close_review_dialog is not None)
        self._bank_update_button.set_visible(not self._bank_current)
        self._delete_button.set_visible(self._has_connection_content())
        self._bank_update_button.set_sensitive(not busy and not self._bank_check_active
                                               and not self._fetching)
        self._refresh_close_review()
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
            self._detection_timeout_spin,
            self._detection_stall_spin,
        ):
            widget.set_sensitive(not busy)
        self._usage_check.set_sensitive(
            not busy and self._protocol_value() != RESPONSES
        )
        for checkbox in self._model_checkboxes:
            checkbox.set_sensitive(not busy)
        models_ready = self._models_fetched and bool(self._model_rows) and not busy
        self._search.set_sensitive(models_ready)
        bulk_ready = models_ready and bool(self._visible_checkboxes())
        for widget in (self._select_all_button, self._clear_models_button):
            widget.set_sensitive(bulk_ready)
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
        self._start_button.set_sensitive(requirement is None and not busy)
        self._start_hint.set_text(hint)
        self._start_hint.set_tooltip_text(requirement or full_scope)
        self._start_button.update_property([Gtk.AccessibleProperty.DESCRIPTION], [description])
        self._show_key_status()
        self._forget_button.set_sensitive(not busy and bool(self._effective_key()))
        self._update_models_scroll_height()
        self._refresh_setup_step_summaries()
        self._results_setup_button.set_sensitive(not busy)
        self._fp_setup_button.set_sensitive(not busy)
        for mode, buttons in self._result_actions.items():
            for button in buttons:
                button.set_sensitive(not busy)
            buttons[-1].set_sensitive(not busy and self._snapshots[mode] is not None and self._has_results(mode))
            row = buttons[0].get_parent()
            row.set_visible(self._snapshots[mode] is not None or self._has_results(mode))
        stopping = (self._fingerprint_session.stopping if self._fingerprint_session
                    else self._stop_event.is_set())
        self._stop_button.set_visible(self._queue_active)
        self._stop_button.set_sensitive(self._queue_active and not stopping)
