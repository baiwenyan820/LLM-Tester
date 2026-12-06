from __future__ import annotations

import contextlib
import json
import os
import queue
import tempfile
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

from .api import CHAT_COMPLETIONS, PROTOCOLS
from .reasoning import ReasoningOverride, validate_reasoning_controls

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "llm-model-tester"
PROFILES_PATH = CONFIG_DIR / "profiles.json"
CONFIG_PATH = CONFIG_DIR / "config.json"

_SCHEMA_NAME = "com.devbulk.LlmModelTester.Profile"
_CORRUPT_SUFFIX_FORMAT = "%Y%m%d-%H%M%S"
_URL_ERROR = "Base URL must start with http:// or https:// and include a host."


@dataclass
class Profile:
    id: str
    name: str
    base_url: str
    protocol: str = CHAT_COMPLETIONS


@dataclass(frozen=True)
class LastConfig:
    profile_id: str = ""
    prompt: str = "Explain what a GPU is in 3 sentences."
    runs: int = 5
    max_tokens: int = 256
    stall_timeout_s: int = 60
    max_duration_s: int = 300
    request_usage: bool = True
    test_type: str = "fingerprints"
    rounds: int = 1
    detection_timeout_s: int = 120
    selected_models: tuple[str, ...] = ()
    reasoning_max_tokens: int = 4096
    reasoning_timeout_s: int = 120
    reasoning_sweep: bool = True
    reasoning_overrides: tuple[ReasoningOverride, ...] = ()


def new_profile(name: str = "New profile", base_url: str = "") -> Profile:
    return Profile(uuid.uuid4().hex, name, base_url)


def _parse_profiles(data: object) -> list[Profile]:
    if not isinstance(data, dict):
        raise ValueError("Profile file must be a JSON object.")
    version = data.get("version")
    if type(version) is not int or version != 1:
        raise ValueError("Unsupported profile file version.")
    entries = data.get("profiles")
    if not isinstance(entries, list):
        raise ValueError("Profile list is missing.")
    profiles: list[Profile] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Profile entry must be an object.")
        profile_id = entry.get("id")
        name = entry.get("name")
        base_url = entry.get("base_url")
        if not (isinstance(profile_id, str) and isinstance(name, str) and isinstance(base_url, str)):
            raise ValueError("Profile entry fields must be strings.")
        protocol = entry.get("protocol", CHAT_COMPLETIONS)
        if not isinstance(protocol, str) or protocol not in PROTOCOLS:
            protocol = CHAT_COMPLETIONS
        profiles.append(Profile(profile_id, name, base_url, protocol))
    return profiles


def _backup_corrupt(path: Path) -> str:
    stamp = datetime.now().strftime(_CORRUPT_SUFFIX_FORMAT)
    backup = path.with_name(f"{path.name}.corrupt-{stamp}")
    os.replace(path, backup)
    return f"Profiles file was corrupt; backed up to {backup}."


def load_profiles(path: Path = PROFILES_PATH) -> tuple[list[Profile], str | None]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return [], None
    try:
        profiles = _parse_profiles(json.loads(raw.decode("utf-8")))
    except (ValueError, TypeError):
        return [], _backup_corrupt(path)
    return profiles, None


def save_profiles(profiles: list[Profile], path: Path = PROFILES_PATH) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "profiles": [
            {
                "id": profile.id,
                "name": profile.name,
                "base_url": profile.base_url,
                "protocol": profile.protocol,
            }
            for profile in profiles
        ],
    }
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False, encoding="utf-8"
        ) as tmp:
            tmp_name = tmp.name
            json.dump(payload, tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except BaseException:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
        raise


_CONFIG_TEST_TYPES = {"latency", "fingerprints", "reasoning"}


def _parse_reasoning_overrides(value: object) -> tuple[ReasoningOverride, ...]:
    if not isinstance(value, list):
        return ()
    overrides: list[ReasoningOverride] = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        scope = tuple(entry.get(name) for name in ("profile_id", "endpoint_scope", "protocol", "model"))
        if not all(isinstance(field, str) and field.strip() for field in scope):
            continue
        profile_id, endpoint_scope, protocol, model = scope
        if protocol not in PROTOCOLS or len(endpoint_scope) != 64 or any(
            char not in "0123456789abcdef" for char in endpoint_scope
        ):
            continue
        off_json, on_json = (entry.get(name) for name in ("off_json", "on_json"))
        if not all(isinstance(field, str) for field in (off_json, on_json)):
            off_json = on_json = ""
        else:
            try:
                off_json, on_json = validate_reasoning_controls(off_json, on_json, protocol=protocol)
            except ValueError:
                # Keep invalid saved controls visible instead of enabling automatic defaults.
                pass
        override = ReasoningOverride(profile_id, endpoint_scope, protocol, model, off_json, on_json)
        overrides.append(override)
    return tuple(overrides)


def load_config(path: Path | None = None) -> LastConfig:
    source = CONFIG_PATH if path is None else path
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return LastConfig()
    if not isinstance(data, dict):
        return LastConfig()
    version = data.get("version", 1)
    if type(version) is not int or version not in (1, 2):
        return LastConfig()
    defaults = LastConfig()

    def text(name: str) -> str:
        value = data.get(name, getattr(defaults, name))
        return value if isinstance(value, str) else getattr(defaults, name)

    def integer(name: str) -> int:
        value = data.get(name, getattr(defaults, name))
        return value if type(value) is int else getattr(defaults, name)

    def bounded_integer(name: str, minimum: int, maximum: int) -> int:
        value = integer(name)
        return value if minimum <= value <= maximum else getattr(defaults, name)

    test_type = text("test_type")
    request_usage = data.get("request_usage", defaults.request_usage)
    reasoning_sweep = data.get("reasoning_sweep", defaults.reasoning_sweep)
    models = data.get("selected_models", defaults.selected_models)
    return LastConfig(
        profile_id=text("profile_id"),
        prompt=text("prompt"),
        runs=integer("runs"),
        max_tokens=integer("max_tokens"),
        stall_timeout_s=integer("stall_timeout_s"),
        max_duration_s=integer("max_duration_s"),
        request_usage=request_usage if type(request_usage) is bool else defaults.request_usage,
        test_type=test_type if test_type in _CONFIG_TEST_TYPES else defaults.test_type,
        rounds=integer("rounds"),
        detection_timeout_s=integer("detection_timeout_s"),
        reasoning_max_tokens=bounded_integer("reasoning_max_tokens", 1, 32768),
        reasoning_timeout_s=bounded_integer("reasoning_timeout_s", 5, 600),
        reasoning_sweep=reasoning_sweep if type(reasoning_sweep) is bool else defaults.reasoning_sweep,
        reasoning_overrides=_parse_reasoning_overrides(data.get(
            "reasoning_declarations" if version == 1 else "reasoning_overrides"
        )),
        selected_models=(
            tuple(models)
            if isinstance(models, list) and all(isinstance(item, str) for item in models)
            else defaults.selected_models
        ),
    )


def save_config(config: LastConfig, path: Path | None = None) -> None:
    target = CONFIG_PATH if path is None else path
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = {
        "version": 2,
        "profile_id": config.profile_id,
        "prompt": config.prompt,
        "runs": config.runs,
        "max_tokens": config.max_tokens,
        "stall_timeout_s": config.stall_timeout_s,
        "max_duration_s": config.max_duration_s,
        "request_usage": config.request_usage,
        "test_type": config.test_type,
        "rounds": config.rounds,
        "detection_timeout_s": config.detection_timeout_s,
        "selected_models": list(config.selected_models),
        "reasoning_max_tokens": config.reasoning_max_tokens,
        "reasoning_timeout_s": config.reasoning_timeout_s,
        "reasoning_sweep": config.reasoning_sweep,
        "reasoning_overrides": [asdict(override) for override in config.reasoning_overrides],
    }
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=target.parent, delete=False, encoding="utf-8"
        ) as tmp:
            tmp_name = tmp.name
            json.dump(payload, tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, target)
    except BaseException:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
        raise


def validate_base_url(text: str) -> str | None:
    candidate = text.strip()
    if not candidate:
        return "Base URL is required."
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return _URL_ERROR
    return None


class KeyStore(Protocol):
    def get(self, profile_id: str) -> str | None: ...

    def set(self, profile_id: str, label: str, secret: str) -> None: ...

    def clear(self, profile_id: str) -> None: ...


class _KeyMutationQueue:
    def __init__(
        self,
        store: Callable[[], KeyStore],
        on_saved: Callable[[str], None],
        on_error: Callable[[str], None],
    ) -> None:
        self._store = store
        self._on_saved = on_saved
        self._on_error = on_error
        self._queue: queue.Queue[tuple[str, tuple[str, ...]]] = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def set(self, profile_id: str, label: str, secret: str) -> None:
        self._queue.put(("set", (profile_id, label, secret)))

    def clear(self, profile_id: str) -> None:
        self._queue.put(("clear", (profile_id,)))

    def _run(self) -> None:
        while True:
            action, args = self._queue.get()
            try:
                if action == "set":
                    self._store().set(*args)
                    self._on_saved(args[0])
                else:
                    self._store().clear(*args)
            except Exception as exc:
                self._on_error(str(exc) or type(exc).__name__)


class SecretStore:
    def __init__(self, secret: Any) -> None:
        self._secret = secret
        self._schema = secret.Schema.new(
            _SCHEMA_NAME,
            secret.SchemaFlags.NONE,
            {"profile_id": secret.SchemaAttributeType.STRING},
        )

    def get(self, profile_id: str) -> str | None:
        value = self._secret.password_lookup_sync(
            self._schema, {"profile_id": profile_id}, None
        )
        return value if value else None

    def set(self, profile_id: str, label: str, secret: str) -> None:
        stored = self._secret.password_store_sync(
            self._schema,
            {"profile_id": profile_id},
            self._secret.COLLECTION_DEFAULT,
            label,
            secret,
            None,
        )
        if not stored:
            raise RuntimeError("Secret service rejected the key.")

    def clear(self, profile_id: str) -> None:
        self._secret.password_clear_sync(self._schema, {"profile_id": profile_id}, None)


class SessionKeyStore:
    def __init__(self) -> None:
        self._keys: dict[str, str] = {}

    def get(self, profile_id: str) -> str | None:
        return self._keys.get(profile_id) or None

    def set(self, profile_id: str, label: str, secret: str) -> None:
        self._keys[profile_id] = secret

    def clear(self, profile_id: str) -> None:
        self._keys.pop(profile_id, None)


def make_key_store() -> KeyStore:
    try:
        import gi

        gi.require_version("Secret", "1")
        from gi.repository import Secret
    except (ImportError, ValueError):
        return SessionKeyStore()
    return SecretStore(Secret)
