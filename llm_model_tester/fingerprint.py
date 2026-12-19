from __future__ import annotations

import base64
import binascii
import contextlib
import fcntl
import gzip
import hashlib
import hmac
import io
import json
import math
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx

from . import profiles
from .api import CHAT_COMPLETIONS, RESPONSES


PROJECT_DIR = Path(__file__).resolve().parent.parent
FPD_SCRIPT = PROJECT_DIR / "node_modules" / "lmfpd" / "bin" / "fpd.js"
FPD_STALL_GUARD = Path(__file__).resolve().parent / "fpd_stall_guard.cjs"
STALL_TIMEOUT_ENV = "FPD_STALL_TIMEOUT_MS"
STALL_ERROR_PREFIX = "Response stalled: "


@dataclass(frozen=True)
class DetectionConfig:
    rounds: int
    timeout_s: int
    stall_timeout_s: int
    protocol: str = CHAT_COMPLETIONS


@dataclass(frozen=True)
class Candidate:
    model: str
    display_name: str
    family_name: str
    score: float
    probability: float | None


_NO_IDENTIFIED_REPLY_LABELS = ("Not like a language model reply", "Not a model reply")

@dataclass(frozen=True)
class DetectionRound:
    index: int
    label: str
    reason: str
    used_outputs: int
    sample_count: int
    candidates: tuple[Candidate, ...]
    error: str | None = None
    sample_errors: tuple[tuple[int, str], ...] = ()

@dataclass(frozen=True)
class RoundLeaderCount:
    model: str
    display_name: str
    round_indices: tuple[int, ...]


def _status_prefix(text: str) -> int | None:
    match = re.match(r"HTTP (\d{3})\b", text)
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class ModelDetection:
    model: str
    requested_rounds: int
    rounds: tuple[DetectionRound, ...] = ()
    error: str | None = None
    cancelled: bool = False
    bank_models: int | None = None

    @property
    def scored_rounds(self) -> int:
        return sum(bool(round_.candidates) for round_ in self.rounds)

    @property
    def latest_scored_round(self) -> DetectionRound | None:
        return next((round_ for round_ in reversed(self.rounds) if round_.candidates), None)

    @property
    def round_leader_counts(self) -> tuple[RoundLeaderCount, ...]:
        leaders: dict[str, tuple[str, list[int]]] = {}
        for round_ in self.rounds:
            if not round_.candidates or round_.label in _NO_IDENTIFIED_REPLY_LABELS:
                continue
            candidate = round_.candidates[0]
            if candidate.model in leaders:
                leaders[candidate.model][1].append(round_.index)
            else:
                leaders[candidate.model] = (candidate.display_name, [round_.index])
        return tuple(
            RoundLeaderCount(model, display_name, tuple(indices))
            for model, (display_name, indices) in leaders.items()
        )

    @property
    def error_texts(self) -> tuple[str, ...]:
        texts: list[str] = []
        if self.error:
            texts.append(self.error)
        for round_ in self.rounds:
            if round_.error:
                texts.append(round_.error)
            texts.extend(error for _, error in round_.sample_errors)
        return tuple(texts)

    @property
    def stalled(self) -> bool:
        return any(text.startswith(STALL_ERROR_PREFIX) for text in self.error_texts)

    @property
    def http_statuses(self) -> frozenset[int]:
        return frozenset(
            status for text in self.error_texts
            if (status := _status_prefix(text)) is not None
        )

    @property
    def calibrated_probability(self) -> float | None:
        latest = self.latest_scored_round
        if latest is None or latest.label != "Calibrated ranking":
            return None
        if latest.used_outputs != 3 or latest.sample_count != 3:
            return None
        probability = latest.candidates[0].probability
        return probability if probability is not None and 0 <= probability <= 1 else None

    @property
    def evidence_status(self) -> str:
        latest = self.latest_scored_round
        if latest is None:
            return "No ranking"
        if self.calibrated_probability is not None:
            return "Complete ranking"
        if latest.label in ("Partial sample ranking", "Partial ranking", "Partial"):
            return "Partial ranking"
        if latest.label in _NO_IDENTIFIED_REPLY_LABELS:
            return "No identified reply"
        return "Uncalibrated ranking"


@dataclass(frozen=True)
class DetectionProgress:
    kind: str
    model: str | None = None
    total: int = 0
    completed: int = 0
    rounds: int = 0
    result: ModelDetection | None = None
    reason: str = ""
    message: str = ""


def detector_problem() -> str | None:
    if shutil.which("node") is None:
        return "Fingerprint detector requires Node.js 22+ on PATH."
    if not FPD_SCRIPT.is_file():
        return "Fingerprint detector is not installed. Run pnpm install in llm-model-tester."
    if not FPD_STALL_GUARD.is_file():
        return "Fingerprint stall guard is missing. Restore llm_model_tester/fpd_stall_guard.cjs."
    return None


def build_command(
    config: DetectionConfig, output_path: Path | None = None
) -> list[str]:
    command = [
        "node", "--require", str(FPD_STALL_GUARD), str(FPD_SCRIPT), "detect", "--api",
        "responses" if config.protocol == RESPONSES else "cc", "--count", "3",
        "--parallel", "1", "--repeat", str(config.rounds),
        "--timeout", str(config.timeout_s), "--no-update-check",
    ]
    if output_path is not None:
        command += ["--output", str(output_path)]
    return command


def build_env(
    base_url: str,
    api_key: str,
    model: str,
    stall_timeout_s: int,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env.update(BASE_URL=base_url, API_KEY=api_key, MODEL=model)
    env[STALL_TIMEOUT_ENV] = str(stall_timeout_s * 1000)
    return env


_ROUND_PREFIX = re.compile(r"^\[(\d+)/(\d+)\]\s*")


def _progress_message(line: str) -> str | None:
    text = line.strip()
    if not text:
        return None
    match = _ROUND_PREFIX.match(text)
    if match:
        remainder = text[match.end():]
        if remainder[:1].isalpha():
            remainder = remainder[:1].upper() + remainder[1:]
        return f"Round {match.group(1)}/{match.group(2)}: {remainder}"
    return text[:1].upper() + text[1:] if text[:1].isalpha() else text


def _read_report(output_path: Path, stdout: str) -> str:
    try:
        return output_path.read_text(encoding="utf-8")
    except OSError:
        return stdout


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _count(value: object, default: int = 0) -> int:
    return value if type(value) is int and value >= 0 else default


def _number(value: object) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if float("-inf") < number < float("inf") else None


def _parse_round(value: object, index: int) -> DetectionRound:
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    samples = value.get("samples", [])
    if not isinstance(samples, list) or any(not isinstance(sample, dict) for sample in samples):
        raise ValueError("samples must be a list of objects")
    analysis = value.get("analysis")
    if analysis is None:
        analysis = {}
    if not isinstance(analysis, dict):
        raise ValueError("analysis must be an object")
    results = analysis.get("results", [])
    if not isinstance(results, list):
        raise ValueError("analysis.results must be a list")
    evidence = analysis.get("evidence")
    if not isinstance(evidence, dict):
        evidence = {}
    candidates = []
    for entry in results:
        if not isinstance(entry, dict):
            continue
        model = _text(entry.get("model"))
        score = _number(entry.get("score"))
        if not model or score is None:
            continue
        probability = _number(entry.get("probability"))
        if probability is not None and not 0 <= probability <= 1:
            probability = None
        candidates.append(Candidate(
            model, _text(entry.get("display_name")) or model,
            _text(entry.get("family_name")), score, probability,
        ))
    error = _text(value.get("error")) or None
    label = (_text(evidence.get("label")) or "Uncalibrated ranking") if candidates else "Not scored"
    reason = (_text(evidence.get("reason")) or "No ranking was produced.") if candidates else (error or "No ranking was produced.")
    return DetectionRound(
        index=_count(value.get("index"), index) or index,
        label=label,
        reason=reason,
        used_outputs=_count(analysis.get("used_outputs")),
        sample_count=len(samples),
        candidates=tuple(candidates),
        error=error,
        sample_errors=tuple(
            (sample_index, error_text)
            for sample_index, sample in enumerate(samples, 1)
            if (error_text := _text(sample.get("error")))
        ),
    )


def parse_report(
    model: str,
    stdout: str = "",
    stderr: str = "",
    returncode: int = 0,
    fallback_rounds: int = 1,
    *,
    report_text: str | None = None,
) -> ModelDetection:
    text = stdout if report_text is None else report_text
    try:
        report = json.loads(text)
    except (ValueError, RecursionError):
        lines = [line.strip() for line in stderr.splitlines() if line.strip()]
        error = next((line.removeprefix("Error:").strip() for line in lines if line.startswith("Error:")), None)
        return ModelDetection(
            model, fallback_rounds,
            error=error or (lines[-1] if lines else f"Detector exited with status {returncode}."),
        )
    if not isinstance(report, dict) or report.get("schema") != "fpd-detection-v1":
        return ModelDetection(model, fallback_rounds, error="Detector returned an unsupported report schema.")
    if not isinstance(report.get("rounds"), list):
        return ModelDetection(model, fallback_rounds, error="Detector report rounds must be a list.")
    requested_rounds = _count(report.get("requested_rounds"), fallback_rounds) or fallback_rounds
    bank = report.get("bank")
    bank_models = bank.get("models") if isinstance(bank, dict) else None
    if type(bank_models) is not int or bank_models < 0:
        bank_models = None
    cancelled = report.get("cancelled") is True
    rounds = []
    for index, round_ in enumerate(report["rounds"], 1):
        try:
            rounds.append(_parse_round(round_, index))
        except ValueError as exc:
            return ModelDetection(
                model, requested_rounds, error=f"Detector report round {index} is malformed: {exc}.",
                cancelled=cancelled, bank_models=bank_models,
            )
    return ModelDetection(model, requested_rounds, tuple(rounds), cancelled=cancelled, bank_models=bank_models)


def _redact_result(result: ModelDetection, api_key: str) -> ModelDetection:
    def strings():
        yield result.model
        yield result.error
        for round_ in result.rounds:
            yield round_.label
            yield round_.reason
            yield round_.error
            for _, error in round_.sample_errors:
                yield error
            for candidate in round_.candidates:
                yield candidate.model
                yield candidate.display_name
                yield candidate.family_name

    if not api_key or not any(api_key in text for text in strings() if text is not None):
        return result

    def redact(text: str | None) -> str | None:
        return text.replace(api_key, "[REDACTED]") if text is not None else None

    return replace(
        result,
        model=redact(result.model),
        error=redact(result.error),
        rounds=tuple(replace(
            round_, label=redact(round_.label), reason=redact(round_.reason),
            error=redact(round_.error),
            sample_errors=tuple((index, redact(error)) for index, error in round_.sample_errors),
            candidates=tuple(replace(
                candidate, model=redact(candidate.model), display_name=redact(candidate.display_name),
                family_name=redact(candidate.family_name),
            ) for candidate in round_.candidates),
        ) for round_ in result.rounds),
    )


class FingerprintSession:
    def __init__(
        self,
        models: Sequence[str],
        base_url: str,
        api_key: str,
        config: DetectionConfig,
        emit: Callable[[DetectionProgress], None],
        *,
        run_model: Callable[[str], ModelDetection] | None = None,
        popen: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
    ) -> None:
        self.models = tuple(models)
        self.base_url = base_url
        self._api_key = api_key
        self.config = config
        self._emit = emit
        self._run_model = run_model or self._run_detector
        self._popen = popen
        self._stop = threading.Event()
        self._process_lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._current_model = ""

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def start(self) -> None:
        threading.Thread(target=self.run, daemon=True).start()

    def run(self) -> None:
        total = len(self.models)
        completed = 0
        reason = "completed"
        message = ""
        try:
            if not self._api_key:
                raise ValueError("Fingerprint detection requires an API key. Enter one or use a profile with a stored key.")
            for model in self.models:
                if self.stopping:
                    reason = "stopped"
                    break
                self._current_model = model
                self._emit(DetectionProgress(
                    "model_started", model=model.replace(self._api_key, "[REDACTED]"),
                    total=total, completed=completed, rounds=self.config.rounds,
                ))
                try:
                    result = (
                        ModelDetection(model, self.config.rounds, cancelled=True)
                        if self.stopping else self._run_model(model)
                    )
                except OSError as exc:
                    result = ModelDetection(model, self.config.rounds, error=f"Detector could not run: {exc}")
                result = _redact_result(result, self._api_key)
                completed += 1
                self._emit(DetectionProgress(
                    "model_finished", model=result.model, total=total,
                    completed=completed, rounds=self.config.rounds, result=result,
                ))
                if self.stopping or result.cancelled:
                    reason = "stopped"
                    break
            if self.stopping:
                reason = "stopped"
        except Exception as exc:
            reason = "error"
            message = str(exc).replace(self._api_key, "[REDACTED]") if self._api_key else str(exc)
        finally:
            self._emit(DetectionProgress(
                "queue_done", total=total, completed=completed, reason=reason, message=message,
            ))

    @staticmethod
    def _terminate(process: subprocess.Popen[str]) -> None:
        try:
            if process.poll() is None:
                process.terminate()
        except OSError:
            pass

    def _progress_report(self) -> Callable[[str], None]:
        def report(line: str) -> None:
            message = _progress_message(line)
            if message is None:
                return
            model = self._current_model
            if self._api_key:
                message = message.replace(self._api_key, "[REDACTED]")
                model = model.replace(self._api_key, "[REDACTED]")
            self._emit(DetectionProgress(
                "model_progress", model=model, total=len(self.models),
                rounds=self.config.rounds, message=message,
            ))
        return report

    def stop(self) -> None:
        self._stop.set()
        with self._process_lock:
            if self._process is not None:
                self._terminate(self._process)

    def _run_detector(self, model: str) -> ModelDetection:
        temp_dir = tempfile.TemporaryDirectory(prefix="llm-model-tester-fpd-")
        report_path = Path(temp_dir.name) / "report.json"
        stderr_lines: list[str] = []
        try:
            process = self._popen(
                build_command(self.config, report_path), stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", env=build_env(self.base_url, self._api_key, model, self.config.stall_timeout_s),
            )
            with self._process_lock:
                self._process = process
                if self.stopping:
                    self._terminate(process)
            progress = self._progress_report()

            def read_stderr() -> None:
                stderr = getattr(process, "stderr", None)
                if stderr is None or not hasattr(stderr, "readline"):
                    return
                reporting = True
                try:
                    for line in iter(stderr.readline, ""):
                        stderr_lines.append(line)
                        if not reporting:
                            continue
                        try:
                            progress(line)
                        except Exception:
                            # A broken UI sink must not stop draining the pipe.
                            reporting = False
                except (OSError, ValueError):
                    return

            reader = threading.Thread(target=read_stderr, daemon=True)
            reader.start()
            try:
                process.wait()
                reader.join(timeout=1)
                stdout_pipe = getattr(process, "stdout", None)
                try:
                    stdout = stdout_pipe.read() if hasattr(stdout_pipe, "read") else ""
                except (OSError, ValueError):
                    stdout = ""
                return parse_report(
                    model, stdout, "".join(stderr_lines), process.returncode,
                    self.config.rounds, report_text=_read_report(report_path, stdout),
                )
            except Exception:
                self._terminate(process)
                raise
            finally:
                with self._process_lock:
                    self._process = None
                for pipe in (
                    getattr(process, "stdout", None),
                    getattr(process, "stderr", None),
                ):
                    if pipe is not None and hasattr(pipe, "close"):
                        with contextlib.suppress(OSError):
                            pipe.close()
        finally:
            with contextlib.suppress(OSError):
                temp_dir.cleanup()


# --- Fingerprint-bank update (npmjs) -----------------------------------------

REGISTRY_BASE = "https://registry.npmjs.org"
LMFPD_PACKAGE = "lmfpd"
UPDATE_CACHE_NAME = "fingerprint-update.json"
UPDATE_CACHE_MAX_AGE_S = 6 * 60 * 60
UPDATE_DOWNLOAD_LIMIT_BYTES = 64 * 1024 * 1024
UPDATE_CHECK_TIMEOUT_S = 10.0
UPDATE_DOWNLOAD_TIMEOUT_S = 120.0
_METADATA_BODY_LIMIT_BYTES = 32 * 1024
_UPDATE_MAX_REDIRECTS = 5
_UPDATE_MAX_SEMANTIC_VERSION = 9007199254740991
_EXTRACT_DECODED_LIMIT_BYTES = 72 * 1024 * 1024
_EXTRACT_PACKAGE_LIMIT_BYTES = 64 * 1024 * 1024
_EXTRACT_MAX_MEMBERS = 4096
_SMI_EXCLUDE = ("API_KEY", "BASE_URL", "MODEL", "NODE_OPTIONS")


@dataclass(frozen=True)
class InstalledBank:
    version: str
    built_at: str
    models: int


@dataclass(frozen=True)
class UpdateCheck:
    installed_version: str
    latest_version: str
    has_update: bool
    error: str | None


@dataclass(frozen=True)
class UpdateProgress:
    kind: str
    percent: int = -1
    installed_version: str = ""
    latest_version: str = ""
    built_at: str = ""
    models: int = 0
    message: str = ""


class UpdateError(RuntimeError):
    """Fingerprint-bank update failure with operation context."""


@dataclass(frozen=True)
class UpdateMetadata:
    version: str
    tarball: str
    shasum: str
    integrity: str
    unpacked_size: int


def version_key(version: object) -> tuple[int, int, int] | None:
    """Stable ASCII numeric triple; None when not a stable numeric version."""
    if not isinstance(version, str) or not version or len(version) >= 64:
        return None
    if not all("\x20" < c < "\x7f" for c in version):
        return None
    parts = version.split(".")
    if len(parts) != 3:
        return None
    numbers: list[int] = []
    for part in parts:
        if not part.isdigit() or (len(part) > 1 and part[0] == "0"):
            return None
        value = int(part)
        if value > _UPDATE_MAX_SEMANTIC_VERSION:
            return None
        numbers.append(value)
    return (numbers[0], numbers[1], numbers[2])


def update_available(installed: str, latest: str) -> bool:
    """True only when both versions are valid and latest is strictly newer."""
    installed_key = version_key(installed)
    latest_key = version_key(latest)
    if installed_key is None or latest_key is None:
        return False
    return latest_key > installed_key


def installed_bank(package_dir: Path | None = None) -> InstalledBank:
    """Read the installed bank; per-file failures empty only affected fields."""
    root = package_dir if package_dir is not None else FPD_SCRIPT.parent.parent
    version = ""
    raw = _read_json(root / "package.json")
    if isinstance(raw, dict) and isinstance(raw.get("version"), str):
        version = raw["version"]
    built_at = ""
    models = 0
    bank = _read_json(root / "data" / "unified_bank.json")
    if isinstance(bank, dict):
        if isinstance(bank.get("built_at"), str):
            built_at = bank["built_at"]
        if isinstance(bank.get("models"), list):
            models = len(bank["models"])
    return InstalledBank(version=version, built_at=built_at, models=models)


def _read_json(path: Path) -> object | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _is_stopped(stopped: object) -> bool:
    if stopped is None or stopped is False:
        return False
    if stopped is True:
        return True
    if isinstance(stopped, (bool, int, float, str)):
        return bool(stopped)
    if isinstance(stopped, (threading.Event, type(threading.Event()))):
        return stopped.is_set()
    if callable(stopped):
        try:
            return bool(stopped())
        except Exception:
            return False
    return False


def _validate_registry_url(url: str, operation: str) -> str:
    """Credential-free HTTPS URL on the exact registry host, standard port."""
    if not isinstance(url, str) or not url:
        raise UpdateError(f"{operation}: the registry URL is missing")
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise UpdateError(f"{operation}: unparseable registry URL: {exc}") from exc
    if parsed.scheme != "https" or parsed.username or parsed.password:
        raise UpdateError(f"{operation}: registry URLs must be credential-free HTTPS on {REGISTRY_BASE}")
    host = parsed.hostname
    if host != "registry.npmjs.org":
        raise UpdateError(f"{operation}: registry URLs must use the exact registry.npmjs.org host")
    if parsed.port not in (None, 443):
        raise UpdateError(f"{operation}: registry URLs must use the standard registry port")
    if parsed.fragment or any(ord(c) < 0x21 for c in url):
        raise UpdateError(f"{operation}: registry URL carries forbidden fragments or control characters")
    return url


def _fetch_metadata(
    client: httpx.Client,
    *,
    budget_s: float = UPDATE_CHECK_TIMEOUT_S,
    stopped: object = None,
) -> dict[str, object]:
    """Streaming GET of /lmfpd/latest: JSON accept, no redirects, 200, <=32 KiB, deadline."""
    if not isinstance(client, httpx.Client):
        raise UpdateError("metadata fetch requires an httpx.Client")
    deadline = time.monotonic() + max(0.0, float(budget_s))

    def _lapsed() -> None:
        if _is_stopped(stopped):
            raise UpdateError("metadata fetch was stopped")
        if time.monotonic() > deadline:
            raise UpdateError("the update check outlived its time budget")

    try:
        request = client.build_request(
            "GET",
            f"{REGISTRY_BASE}/{LMFPD_PACKAGE}/latest",
            headers={"Accept": "application/json"},
            timeout=httpx.Timeout(1, connect=1.0, read=1.0, write=1.0, pool=1.0),
        )
        response = client.send(request, stream=True, follow_redirects=False)
    except (httpx.HTTPError, OSError) as exc:
        raise UpdateError(f"the update check could not reach the registry: {exc}") from exc
    try:
        _lapsed()
        if response.status_code != 200:
            raise UpdateError(f"the update check got HTTP {response.status_code} from the registry")
        declared = response.headers.get("content-length", "")
        if declared and (not declared.isdigit() or int(declared) > _METADATA_BODY_LIMIT_BYTES):
            raise UpdateError("the update check response is too large")
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_bytes():
            _lapsed()
            total += len(chunk)
            if total > _METADATA_BODY_LIMIT_BYTES:
                raise UpdateError("the update check response exceeded its size limit")
            chunks.append(chunk)
        body = b"".join(chunks)
    finally:
        response.close()
    _lapsed()
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise UpdateError(f"the update check response was not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise UpdateError("the update check response was not a JSON object")
    if data.get("name") != LMFPD_PACKAGE:
        raise UpdateError(f"the update check response was not the {LMFPD_PACKAGE} package")
    version = data.get("version")
    if not isinstance(version, str) or version_key(version) is None:
        raise UpdateError("the update check response carried no stable version")
    return data


def _update_cache_path(cache_dir: Path | None) -> Path:
    directory = cache_dir if cache_dir is not None else profiles.CONFIG_DIR
    return directory / UPDATE_CACHE_NAME


def _read_update_cache(path: Path) -> dict[str, object] | None:
    raw = _read_json(path)
    if not isinstance(raw, dict) or raw.get("success") is not True:
        return None
    checked_at = raw.get("checked_at")
    if type(checked_at) not in (int, float) or isinstance(checked_at, bool) or not math.isfinite(float(checked_at)):
        return None
    checked_for = raw.get("checked_for")
    latest = raw.get("latest")
    if not isinstance(checked_for, str) or not isinstance(latest, str):
        return None
    if version_key(checked_for) is None or version_key(latest) is None:
        return None
    age = time.time() - float(checked_at)
    if age < 0 or age >= UPDATE_CACHE_MAX_AGE_S:
        return None
    return raw


def check_for_update(
    client: httpx.Client,
    *,
    budget_s: float = UPDATE_CHECK_TIMEOUT_S,
    cache_dir: Path | None = None,
    package_dir: Path | None = None,
    stopped: object = None,
) -> UpdateCheck:
    """Installed bank at package_dir plus a registry check, with a six-hour success cache."""
    bank = installed_bank(package_dir)
    cache_path = _update_cache_path(cache_dir)
    cached = _read_update_cache(cache_path)
    if cached is not None and cached.get("checked_for") == bank.version:
        latest = str(cached["latest"])
        available = update_available(bank.version, latest)
        return UpdateCheck(bank.version, latest, available, None)
    try:
        data = _fetch_metadata(client, budget_s=budget_s, stopped=stopped)
        latest = str(data.get("version", ""))
    except UpdateError as exc:
        return UpdateCheck(bank.version, "", False, str(exc))
    if version_key(latest) is None:
        return UpdateCheck(bank.version, "", False, "the registry reported no stable version")
    if version_key(bank.version) is None:
        return UpdateCheck(
            bank.version, latest, False,
            "The installed version could not be read; run the update manually to recover.",
        )
    payload: dict[str, object] = {
        "checked_at": time.time(),
        "checked_for": bank.version,
        "latest": latest,
        "success": True,
    }
    with contextlib.suppress(OSError):
        profiles._write_json(cache_path, payload)
    available = update_available(bank.version, latest)
    return UpdateCheck(bank.version, latest, available, None)


def _parse_metadata(data: dict[str, object]) -> UpdateMetadata:
    """Fresh update metadata: valid dist object, digests, exact unpacked size."""
    version = data.get("version")
    if not isinstance(version, str) or version_key(version) is None:
        raise UpdateError("the update metadata carried no stable version")
    dist = data.get("dist")
    if not isinstance(dist, dict):
        raise UpdateError("the update metadata is missing its dist section")
    tarball = _validate_registry_url(str(dist.get("tarball") or ""), "the update metadata")
    shasum = dist.get("shasum")
    integrity = dist.get("integrity")
    if shasum is not None:
        if not isinstance(shasum, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", shasum):
            raise UpdateError("the update metadata carried a malformed shasum")
        shasum = shasum.lower()
    else:
        shasum = ""
    if integrity is not None:
        if not isinstance(integrity, str) or not _sri_sha512_bytes(integrity):
            raise UpdateError("the update metadata carried a malformed integrity digest")
    else:
        integrity = ""
    if not shasum and not integrity:
        raise UpdateError("the update metadata carried no checksum")
    unpacked = dist.get("unpackedSize")
    if type(unpacked) is not int or isinstance(unpacked, bool) or unpacked < 0:
        raise UpdateError("the update metadata carried no exact unpacked size")
    if unpacked > _EXTRACT_PACKAGE_LIMIT_BYTES:
        raise UpdateError("the update package is too large to install in-app")
    return UpdateMetadata(version, tarball, shasum, integrity, unpacked)


def _sri_sha512_bytes(value: str) -> bytes | None:
    """Exact sha512-<standard base64> SRI whose digest is exactly 64 bytes."""
    match = re.fullmatch(r"sha512-([A-Za-z0-9+/=]+)", value)
    if not match:
        return None
    try:
        digest = base64.b64decode(match.group(1), validate=True)
    except (ValueError, binascii.Error):
        return None
    if len(digest) != 64:
        return None
    if base64.b64encode(digest).decode("ascii") != match.group(1):
        return None
    return digest


def download_tarball(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    limit: int = UPDATE_DOWNLOAD_LIMIT_BYTES,
    timeout: float = UPDATE_DOWNLOAD_TIMEOUT_S,
    emit: Callable[[int], None] | None = None,
    stopped: object = None,
) -> None:
    """Stream the registry tarball to a caller-owned temp path; manual bounded redirects."""
    _validate_registry_url(url, "the download")
    current = url
    hops = 0
    response: httpx.Response | None = None
    failed = False
    try:
        while True:
            _raise_if_stopped(stopped)
            request = client.build_request(
                "GET", current,
                headers={"Accept": "application/octet-stream", "User-Agent": "llm-model-tester"},
                timeout=httpx.Timeout(1, connect=1.0, read=1.0, write=1.0, pool=1.0),
            )
            response = client.send(request, stream=True, follow_redirects=False)
            if response.status_code in (301, 302, 303, 307, 308):
                _raise_if_stopped(stopped)
                location = response.headers.get("location", "")
                if not location:
                    raise UpdateError("the download redirect gave no location")
                current = _validate_registry_url(urljoin(current, location), "the download")
                response.close()
                response = None
                hops += 1
                if hops > _UPDATE_MAX_REDIRECTS:
                    raise UpdateError("the download followed too many redirects")
                continue
            break
        if response.status_code != 200:
            raise UpdateError(f"the download got HTTP {response.status_code}")
        content_length = response.headers.get("content-length", "")
        if content_length and not content_length.isdigit():
            raise UpdateError("the download reported an invalid content length")
        total = int(content_length) if content_length else -1
        if total > limit:
            raise UpdateError("the download is larger than the allowed limit")
        _download_stream(response, dest, total, limit, emit, stopped, timeout)
    except BaseException:
        failed = True
        raise
    finally:
        if response is not None:
            response.close()
        if failed:
            with contextlib.suppress(OSError):
                if dest.exists() and not dest.is_dir():
                    dest.unlink()


def _raise_if_stopped(stopped: object) -> None:
    if _is_stopped(stopped):
        raise UpdateError("the update was stopped")


def _download_stream(
    response: httpx.Response,
    dest: Path,
    total: int,
    limit: int,
    emit: Callable[[int], None] | None,
    stopped: object,
    timeout: float,
) -> None:
    deadline = time.monotonic() + max(0.0, float(timeout))
    received = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as handle:
        for chunk in response.iter_bytes(chunk_size=1024 * 1024):
            _raise_if_stopped(stopped)
            if time.monotonic() > deadline:
                raise UpdateError("the download outlived its time budget")
            if received + len(chunk) > limit:
                raise UpdateError("the download exceeded its size limit")
            received += len(chunk)
            handle.write(chunk)
            if emit is not None and total > 0:
                emit(min(100, int(received * 100 / total)))


def verify_tarball(
    path: Path,
    *,
    shasum: str | None = None,
    integrity: str | None = None,
    stopped: object = None,
) -> None:
    """Single pass; every supplied digest must be well-formed and match."""
    if shasum is not None and not isinstance(shasum, str) or \
            shasum and not re.fullmatch(r"[0-9a-fA-F]{40}", shasum):
        raise UpdateError("the supplied shasum is malformed")
    if integrity is not None and not isinstance(integrity, str) or \
            integrity and not _sri_sha512_bytes(integrity):
        raise UpdateError("the supplied integrity digest is malformed")
    if not shasum and not integrity:
        raise UpdateError("no digest was supplied to verify the tarball")
    digest = hashlib.sha1()
    sri_digest = hashlib.sha512()
    with path.open("rb") as handle:
        while True:
            _raise_if_stopped(stopped)
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            sri_digest.update(chunk)
    if shasum and not hmac.compare_digest(digest.hexdigest().lower(), shasum.lower()):
        raise UpdateError("the tarball failed its SHA-1 checksum")
    if integrity:
        expected = _sri_sha512_bytes(integrity)
        if not hmac.compare_digest(sri_digest.digest(), expected):
            raise UpdateError("the tarball failed its SHA-512 integrity digest")


class _BoundedGzipStream(io.RawIOBase):
    """Gzip decompression capped at cap decoded bytes; the crossing byte never flows out."""

    def __init__(self, source: io.BufferedIOBase, cap: int) -> None:
        super().__init__()
        self._gz = gzip.GzipFile(fileobj=source, mode="rb")
        self._cap = cap
        self._delivered = 0
        self._peek: bytes = b""

    def readable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> bytes:
        remaining = self._cap - self._delivered
        if remaining <= 0:
            # Exact-cap EOF is valid. Only reject if a decoded byte remains beyond it.
            if self._peek or self._decompressed_block():
                raise self._over_cap()
            return b""
        wanted = remaining
        if size is not None and size >= 0:
            wanted = min(wanted, size)
        out = self._peek
        self._peek = b""
        while len(out) < wanted:
            more = self._decompressed_block()
            if not more:
                break
            out += more
        if len(out) > wanted:
            out, self._peek = out[:wanted], out[wanted:]
        if self._delivered + len(out) == self._cap:
            # At the boundary: probe for one more decoded byte and raise if present,
            # so the crossing byte is never delivered to the parser.
            if self._peek or self._decompressed_block():
                raise self._over_cap()
        self._delivered += len(out)
        return out

    def _decompressed_block(self) -> bytes:
        try:
            return self._gz.read(64 * 1024)
        except (OSError, EOFError, zlib.error) as exc:
            raise UpdateError(f"the update archive could not be read: {exc}") from exc

    def _over_cap(self) -> UpdateError:
        return UpdateError("the update archive decoded beyond its size limit")

    def peek(self, n: int = 1) -> bytes:
        out = self._peek
        while len(out) < n:
            more = self._decompressed_block()
            if not more:
                break
            out += more
        if len(out) >= n:
            self._peek = out[n:]
            return out[:n]
        self._peek = b""
        return out

    def close(self) -> None:
        self._gz.close()
        super().close()


def _extract_member_name(value: str) -> list[str]:
    if not value:
        raise UpdateError("the update archive contains an empty entry name")
    if value.startswith("/"):
        raise UpdateError("the update archive contains an absolute entry name")
    raw_parts = value.split("/")
    while raw_parts and raw_parts[0] == ".":
        raw_parts.pop(0)
    if raw_parts and raw_parts[-1] == "":
        raw_parts.pop()
    if not raw_parts or any(part in ("", ".", "..") for part in raw_parts):
        raise UpdateError("the update archive contains an invalid or traversal entry name")
    if any("\\" in part or "\x00" in part for part in raw_parts):
        raise UpdateError("the update archive contains an unsupported entry name")
    return raw_parts


def _reject_symlink_components(path: Path, root: Path) -> None:
    current = path
    while True:
        if current.is_symlink():
            raise UpdateError("the update archive contains a symlink path component")
        if current == root or current == current.parent:
            return
        current = current.parent


def extract_package(tarball: Path, empty_dest: Path, *, stopped: object = None) -> Path:
    """Streaming extraction; only regular files/dirs below package/ are written."""
    if empty_dest.is_symlink():
        raise UpdateError("the extraction destination is a symlink")
    if empty_dest.exists():
        if not empty_dest.is_dir() or any(empty_dest.iterdir()):
            raise UpdateError("the extraction destination must be an empty directory")
    else:
        empty_dest.mkdir(parents=True)
    created_files: list[Path] = []
    created_dirs: list[Path] = []
    stream: _BoundedGzipStream | None = None
    try:
        try:
            source = open(tarball, "rb")
        except OSError as exc:
            raise UpdateError(f"the update tarball could not be opened: {exc}") from exc
        with source:
            stream = _BoundedGzipStream(source, _EXTRACT_DECODED_LIMIT_BYTES)
            try:
                tar = tarfile.open(fileobj=stream, mode="r|", errorlevel=1)
                members_seen: set[str] = set()
                file_targets: set[Path] = set()
                member_count = 0
                declared_bytes = 0
                actual_bytes = 0
                for member in tar:
                    _raise_if_stopped(stopped)
                    member_count += 1
                    if member_count > _EXTRACT_MAX_MEMBERS:
                        raise UpdateError("the update archive has too many entries")
                    pax = getattr(member, "pax_headers", None) or {}
                    if member.issym() or member.islnk():
                        raise UpdateError("the update archive contains a link")
                    if member.isreg():
                        if member.sparse or any(
                            key == "GNU.sparse" or key.startswith("GNU.sparse.")
                            for key in pax
                        ):
                            raise UpdateError("the update archive contains a sparse entry")
                    elif not member.isdir():
                        raise UpdateError("the update archive contains a special file")
                    if member.linkname:
                        raise UpdateError("the update archive contains a link")
                    names = _extract_member_name(member.name)
                    if not names or names[0] != "package":
                        raise UpdateError("the update archive has entries outside package/")
                    relative = "/".join(names[1:])
                    if not relative:
                        if member.isreg():
                            raise UpdateError("the update archive has a file at package/")
                        continue
                    key = relative
                    if key in members_seen:
                        raise UpdateError("the update archive contains duplicate entries")
                    parents = names[1:-1]
                    for depth in range(1, len(parents) + 1):
                        if "/".join(parents[:depth]) in file_targets:
                            raise UpdateError("the update archive has conflicting file and directory entries")
                    if member.isreg():
                        if member.size < 0:
                            raise UpdateError("the update archive has a negative entry size")
                        declared_bytes += member.size
                        if declared_bytes > _EXTRACT_PACKAGE_LIMIT_BYTES:
                            raise UpdateError("the update package is larger than the allowed limit")
                        target = empty_dest.joinpath(*names[1:])
                        _reject_symlink_components(target.parent, empty_dest)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        parent = target.parent
                        while parent != empty_dest:
                            os.chmod(parent, 0o755)
                            parent = parent.parent
                        mode = 0o755 if member.mode & 0o111 else 0o644
                        source_file = tar.extractfile(member)
                        if source_file is None:
                            raise UpdateError("the update archive member could not be read")
                        remainder = member.size
                        with source_file, open(target, "xb") as handle:
                            while remainder > 0:
                                _raise_if_stopped(stopped)
                                chunk = source_file.read(min(64 * 1024, remainder))
                                if not chunk:
                                    raise UpdateError("the update archive entry ended early")
                                actual_bytes += len(chunk)
                                if actual_bytes > _EXTRACT_PACKAGE_LIMIT_BYTES:
                                    raise UpdateError("the update package is larger than the allowed limit")
                                remainder -= len(chunk)
                                handle.write(chunk)
                            handle.flush()
                            os.fsync(handle.fileno())
                        os.chmod(target, mode)
                        created_files.append(target)
                        file_targets.add(key)
                    else:
                        if member.size != 0:
                            raise UpdateError("the update archive has a directory with content")
                        if key in file_targets:
                            raise UpdateError("the update archive has conflicting file and directory entries")
                        target = empty_dest.joinpath(*names[1:])
                        _reject_symlink_components(target.parent, empty_dest)
                        parent = target.parent
                        while parent != empty_dest:
                            parent.mkdir(exist_ok=True)
                            os.chmod(parent, 0o755)
                            parent = parent.parent
                        if target.exists() and not target.is_dir():
                            raise UpdateError("the update archive has conflicting file and directory entries")
                        if not target.exists():
                            target.mkdir()
                            created_dirs.append(target)
                        os.chmod(target, 0o755)
                    members_seen.add(key)
                _raise_if_stopped(stopped)
                if not members_seen:
                    raise UpdateError("the update archive contains no package entries")
            except UpdateError:
                raise
            except (tarfile.TarError, OSError, EOFError, zlib.error) as exc:
                raise UpdateError(f"the update archive could not be read: {exc}") from exc
        return empty_dest
    except BaseException:
        for path in reversed(created_files):
            with contextlib.suppress(OSError):
                path.unlink()
        for path in sorted(created_dirs, key=lambda p: len(p.parts), reverse=True):
            with contextlib.suppress(OSError):
                path.rmdir()
        with contextlib.suppress(OSError):
            for entry in list(empty_dest.iterdir()):
                if entry.is_file() or entry.is_symlink():
                    entry.unlink()
                else:
                    shutil.rmtree(entry)
        raise
    finally:
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()


def _require_regular(package_dir: Path, relative: str) -> Path:
    path = package_dir / relative
    current = path
    while True:
        if current.is_symlink():
            raise UpdateError(f"the extracted package has a symlink at {relative}")
        if current == package_dir or current == current.parent:
            break
        current = current.parent
    try:
        info = path.lstat()
    except OSError as exc:
        raise UpdateError(f"the extracted package is missing {relative}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise UpdateError(f"the extracted package entry {relative} is not a regular file")
    return path


def verify_extracted(package_dir: Path, *, expected_version: str | None = None) -> InstalledBank:
    """Structural validation of an extracted package; no semantic compatibility claim."""
    root = Path(package_dir)
    if not root.is_dir() or root.is_symlink():
        raise UpdateError("the extracted package directory is missing")
    manifest_path = _require_regular(root, "package.json")
    script_path = _require_regular(root, "bin/fpd.js")
    bank_path = _require_regular(root, "data/unified_bank.json")
    detector_path = _require_regular(root, "data/shared_detector.bin")
    tokenizer_path = _require_regular(root, "data/tokenizer_bank.json")
    if not script_path.is_file() or script_path.stat().st_size < 0:
        raise UpdateError("the extracted package has no detector script")
    if detector_path.stat().st_size <= 0:
        raise UpdateError("the extracted package has an empty shared detector")
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("name") != LMFPD_PACKAGE:
        raise UpdateError("the extracted package is not lmfpd")
    version = manifest.get("version")
    if not isinstance(version, str) or version_key(version) is None:
        raise UpdateError("the extracted package has no stable version")
    if expected_version is not None and version != expected_version:
        raise UpdateError(f"the extracted package version {version} does not match {expected_version}")
    bank = _read_json(bank_path)
    if not isinstance(bank, dict):
        raise UpdateError("the extracted package has no unified bank object")
    built_at = bank.get("built_at")
    models = bank.get("models")
    if not isinstance(built_at, str):
        raise UpdateError("the extracted bank has no built_at string")
    if not isinstance(models, list) or not models:
        raise UpdateError("the extracted bank has no models")
    tokenizer = _read_json(tokenizer_path)
    if not isinstance(tokenizer, dict):
        raise UpdateError("the extracted package has no tokenizer bank object")
    return InstalledBank(version=version, built_at=built_at, models=len(models))


_UPDATE_PIN_NAMES = ("package.json", "pnpm-workspace.yaml")
_STALE_PREFIX = ".lmfpd-update-"


def _write_atomic(path: Path, data: bytes, mode: int) -> None:
    """Durable sibling-temp replacement preserving the caller's mode."""
    tmp = path.with_name(f"{_STALE_PREFIX}pin-{path.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(tmp, flags, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_symlink_replace(link_path: Path, target: str) -> None:
    """Atomically point link_path at target via a sibling temporary symlink."""
    tmp = link_path.with_name(f"{_STALE_PREFIX}link-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        os.symlink(target, tmp)
        os.replace(tmp, link_path)
        _fsync_dir(link_path.parent)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _lock_path(project_dir: Path) -> Path:
    return project_dir / "node_modules" / f".{LMFPD_PACKAGE}-update.lock"


class _AdvisoryLock:
    """Nonblocking exclusive flock; the lock file persists as the sole no-op side effect."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._fd: int | None = None

    def acquire(self) -> None:
        try:
            self._fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError as exc:
            raise UpdateError(f"the update lock could not be opened at {self._path}: {exc}") from exc
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(self._fd)
            self._fd = None
            raise UpdateError("Another fingerprint-bank update is already running.") from exc
        except OSError as exc:
            os.close(self._fd)
            self._fd = None
            raise UpdateError(f"the update lock could not be taken: {exc}") from exc

    def release(self) -> None:
        if self._fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(self._fd)
            self._fd = None


def _pin_package_json(data: bytes, old: str, new: str) -> bytes:
    try:
        parsed = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise UpdateError(f"package.json could not be parsed: {exc}") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("dependencies"), dict):
        raise UpdateError("package.json has no dependencies object")
    deps = parsed["dependencies"]
    if deps.get(LMFPD_PACKAGE) != old:
        raise UpdateError(
            f"package.json does not pin {LMFPD_PACKAGE} to {old}; refusing to guess the pin layout"
        )
    pattern = re.compile(rb'("lmfpd"\s*:\s*")' + re.escape(old.encode()) + rb'(")')
    matches = pattern.findall(data)
    if len(matches) != 1:
        raise UpdateError(
            "package.json does not contain exactly one literal lmfpd dependency pin; refusing to rewrite it"
        )
    updated = pattern.sub(lambda m: m.group(1) + new.encode() + m.group(2), data)
    try:
        reparsed = json.loads(updated.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise UpdateError(f"the updated package.json could not be parsed: {exc}") from exc
    if not isinstance(reparsed, dict) or reparsed.get("dependencies", {}).get(LMFPD_PACKAGE) != new:
        raise UpdateError("the updated package.json did not carry the new pin")
    return updated


def _pin_workspace_yaml(data: bytes, old: str, new: str) -> bytes:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UpdateError(f"pnpm-workspace.yaml is not UTF-8: {exc}") from exc
    lines = text.splitlines(keepends=True)
    block_start: int | None = None
    block_end = len(lines)
    for index, line in enumerate(lines):
        if line.startswith("minimumReleaseAgeExclude:"):
            if block_start is not None:
                raise UpdateError("pnpm-workspace.yaml has duplicate minimumReleaseAgeExclude blocks")
            block_start = index
        elif block_start is not None and line and not line[0].isspace() and not line.startswith("#"):
            block_end = index
            break
    if block_start is None:
        raise UpdateError("pnpm-workspace.yaml has no minimumReleaseAgeExclude block")
    old_entry = re.compile(r"^(\s*-\s*['\"]?)lmfpd@" + re.escape(old) + r"(['\"]?\s*(?:#.*)?(?:\r?\n)?)$")
    entry_lines: list[int] = []
    for index in range(block_start + 1, block_end):
        if old_entry.match(lines[index]):
            entry_lines.append(index)
    if len(entry_lines) != 1:
        raise UpdateError(
            f"pnpm-workspace.yaml must list exactly one lmfpd@{old} release-age exception"
        )
    for index, line in enumerate(lines):
        if "lmfpd@" + old in line and index != entry_lines[0]:
            raise UpdateError(f"pnpm-workspace.yaml mentions lmfpd@{old} outside its release-age exception")
    updated_lines = list(lines)
    updated_lines[entry_lines[0]] = old_entry.sub(
        lambda m: m.group(1) + f"lmfpd@{new}" + m.group(2), lines[entry_lines[0]]
    )
    return "".join(updated_lines).encode("utf-8")


def _read_pins(project_dir: Path) -> dict[str, tuple[bytes, int]]:
    pins: dict[str, tuple[bytes, int]] = {}
    for name in _UPDATE_PIN_NAMES:
        path = project_dir / name
        if path.is_symlink() or not path.is_file():
            raise UpdateError(f"{name} must be a regular file in {project_dir}")
        try:
            info = path.stat()
            pins[name] = (path.read_bytes(), stat.S_IMODE(info.st_mode))
        except OSError as exc:
            raise UpdateError(f"{name} could not be read: {exc}") from exc
    return pins


def _prepare_pins(project_dir: Path, current: Mapping[str, tuple[bytes, int]], old: str, new: str) -> dict[str, bytes]:
    prepared = {
        "package.json": _pin_package_json(current["package.json"][0], old, new),
        "pnpm-workspace.yaml": _pin_workspace_yaml(current["pnpm-workspace.yaml"][0], old, new),
    }
    return prepared


def _validate_new_dependencies(old_deps: Mapping[str, str], new_deps: Mapping[str, str], new_version: str) -> None:
    if dict(old_deps) != dict(new_deps):
        raise UpdateError(
            "The new lmfpd release changes its direct dependency graph; this update preserves the "
            "installed dependency set and cannot change it in place. Run "
            f"`pnpm add --save-exact {LMFPD_PACKAGE}@{new_version}` in llm-model-tester to let pnpm "
            "resolve the graph; a plain `pnpm install` with the old pins cannot recover it."
        )


def _dependency_links(old_modules: Path, pnpm_real: Path, old_specs: Mapping[str, str]) -> dict[str, str]:
    links: dict[str, str] = {}
    for entry in sorted(old_modules.iterdir()):
        if entry.name == LMFPD_PACKAGE or entry.name.startswith("."):
            continue
        if entry.name.startswith("@"):
            if not entry.is_dir() or entry.is_symlink():
                raise UpdateError(f"the installed dependency scope {entry.name} is not a directory")
            for child in sorted(entry.iterdir()):
                _validate_dependency_link(child, pnpm_real, f"{entry.name}/{child.name}", links, old_specs)
            continue
        _validate_dependency_link(entry, pnpm_real, entry.name, links, old_specs)
    return links


def _validate_dependency_link(entry: Path, pnpm_real: Path, name: str, links: dict[str, str],
                              old_specs: Mapping[str, str]) -> None:
    if not entry.is_symlink():
        raise UpdateError(f"the installed dependency {name} is not a pnpm sibling symlink")
    raw = os.readlink(entry)
    if not raw:
        raise UpdateError(f"the installed dependency {name} has an empty link target")
    if os.path.isabs(raw):
        raise UpdateError(f"the installed dependency {name} uses an absolute link target")
    resolved = (entry.parent / raw).resolve(strict=False)
    if not resolved.is_relative_to(pnpm_real) or resolved == pnpm_real:
        raise UpdateError(f"the installed dependency {name} does not resolve inside .pnpm")
    manifest_path = resolved / "package.json"
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, dict):
        raise UpdateError(f"the installed dependency {name} has no readable package.json")
    if manifest.get("name") != name:
        raise UpdateError(f"the installed dependency {name} resolves to a different package")
    if name not in old_specs:
        raise UpdateError(f"the installed dependency {name} is missing from its manifest")
    spec = old_specs[name]
    version = manifest.get("version")
    if not isinstance(version, str) or version_key(version) is None:
        raise UpdateError(f"the installed dependency {name} has no readable version")
    if version != spec:
        raise UpdateError(
            f"the installed dependency {name} drifted to {version}; the pinned spec is {spec!r}"
        )
    links[name] = raw


def _copy_package_tree(source: Path, destination: Path, stopped: object) -> None:
    destination.mkdir(parents=True)
    for root, dirs, files in os.walk(source, topdown=True, followlinks=False):
        root_path = Path(root)
        relative = root_path.relative_to(source)
        _raise_if_stopped(stopped)
        for name in list(dirs):
            _raise_if_stopped(stopped)
            src = root_path / name
            if src.is_symlink():
                raise UpdateError("the extracted package contains a symlink")
            dst = destination / relative / name
            dst.mkdir()
            os.chmod(dst, 0o755)
        for name in files:
            _raise_if_stopped(stopped)
            src = root_path / name
            if src.is_symlink() or not src.is_file():
                raise UpdateError("the extracted package contains a non-regular file")
            dst = destination / relative / name
            shutil.copy2(src, dst, follow_symlinks=False)
            mode = 0o755 if os.stat(src).st_mode & 0o111 else 0o644
            os.chmod(dst, mode)


_POPEN_FACTORY = None  # type: object


def _popen_factory(*args, **kwargs):
    factory = _POPEN_FACTORY if _POPEN_FACTORY is not None else subprocess.Popen
    return factory(*args, **kwargs)


def _smoke_environment() -> dict[str, str]:
    env = dict(os.environ)
    for name in _SMI_EXCLUDE:
        env.pop(name, None)
    return env


def _which_node() -> str | None:
    return shutil.which("node")


def _run_smoke(target_entry: Path, stopped: object) -> None:
    """Startup-only node check against the staged entry; inherits the application cwd."""
    node = _which_node()
    if node is None:
        return
    script = target_entry / "node_modules" / LMFPD_PACKAGE / "bin" / "fpd.js"
    command = [node, str(script), "detect", "--help", "--no-update-check"]
    try:
        process = _popen_factory(
            command, cwd=os.getcwd(), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", env=_smoke_environment(),
        )
    except OSError as exc:
        raise UpdateError(f"the fingerprint detector smoke test could not start: {exc}") from exc
    deadline = time.monotonic() + 15.0

    def _terminate() -> None:
        with contextlib.suppress(OSError):
            if process.poll() is None:
                process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=2)

    try:
        while True:
            code = process.poll()
            if code is not None:
                break
            if _is_stopped(stopped):
                _terminate()
                raise UpdateError("the update was stopped during the smoke test")
            if time.monotonic() > deadline:
                _terminate()
                raise UpdateError("the fingerprint detector smoke test timed out")
            time.sleep(0.05)
        output = ""
        if process.stdout is not None:
            with contextlib.suppress(Exception):
                output = process.stdout.read()
        if code != 0:
            detail = " ".join(output.split())[:500]
            raise UpdateError(
                f"the fingerprint detector smoke test failed with exit code {code}"
                + (f": {detail}" if detail else "")
            )
    finally:
        if process.stdout is not None:
            with contextlib.suppress(Exception):
                process.stdout.close()




def _stale_offender_paths(project_dir: Path, pnpm_dir: Path, modules_dir: Path) -> list[Path]:
    offenders: list[Path] = []
    seen: set[Path] = set()
    for directory in (pnpm_dir, modules_dir, project_dir):
        try:
            entries = list(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry in seen:
                continue
            seen.add(entry)
            if entry.name.startswith(f"{LMFPD_PACKAGE}@") or entry.name.startswith(_STALE_PREFIX):
                offenders.append(entry)
    return offenders


def _top_level_link(project_dir: Path) -> tuple[Path, str]:
    link = project_dir / "node_modules" / LMFPD_PACKAGE
    if not link.is_symlink():
        raise UpdateError(f"the installed detector link is missing or not a symlink: {link}")
    raw = os.readlink(link)
    if not raw or raw.startswith("/"):
        raise UpdateError(
            f"the installed detector link must be a relative project link, found: {raw or '(empty)'}"
        )
    if not raw.startswith(f".pnpm/{LMFPD_PACKAGE}@"):
        raise UpdateError(f"the installed detector link has an unexpected shape: {raw}")
    return link, raw


def _live_installed_version(project_dir: Path) -> tuple[str, Path, Path]:
    """Top link version plus old entry and modules dir; recovers only for a valid shape."""
    link, raw = _top_level_link(project_dir)
    match = re.fullmatch(r"\.pnpm/lmfpd@([^/]+)/node_modules/lmfpd", raw)
    if match is None:
        raise UpdateError(f"the installed detector link has an unexpected shape: {raw}")
    version = match.group(1)
    if version_key(version) is None:
        raise UpdateError(f"the installed detector version is not a stable version: {version}")
    real_pnpm = project_dir / "node_modules" / ".pnpm"
    if not real_pnpm.is_dir() or real_pnpm.is_symlink():
        raise UpdateError(f"the pnpm store is missing: {real_pnpm}")
    old_entry = real_pnpm / f"lmfpd@{version}"
    if not old_entry.is_dir() or old_entry.is_symlink():
        raise UpdateError(f"the installed pnpm entry is missing: {old_entry}")
    old_modules = old_entry / "node_modules"
    if not old_modules.is_dir():
        raise UpdateError(f"the installed entry has no node_modules: {old_modules}")
    manifest = _read_json(old_modules / LMFPD_PACKAGE / "package.json")
    if not isinstance(manifest, dict) or manifest.get("version") != version:
        raise UpdateError(f"the installed entry manifest disagrees with {version}")
    return version, old_entry, old_modules


def _dependency_map(manifest: object, context: str) -> dict[str, str]:
    if not isinstance(manifest, dict):
        raise UpdateError(f"{context} is not a package manifest")
    deps = manifest.get("dependencies")
    if deps is None:
        return {}
    if not isinstance(deps, dict):
        raise UpdateError(f"{context} has a non-object dependencies section")
    specs: dict[str, str] = {}
    for name, spec in deps.items():
        if not isinstance(name, str) or not isinstance(spec, str):
            raise UpdateError(f"{context} has an invalid dependency entry")
        specs[name] = spec
    return specs


def _staged_dependency_links(
    staging_modules: Path, links: Mapping[str, str], specs: Mapping[str, str], pnpm_real: Path
) -> None:
    for name, raw_target in sorted(links.items()):
        dest = staging_modules / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            raise UpdateError(f"the staged dependency path is not empty: {dest}")
        os.symlink(raw_target, dest)
        resolved = dest.resolve(strict=True)
        if not resolved.is_relative_to(pnpm_real.resolve()):
            raise UpdateError(f"the staged dependency {name} does not resolve inside .pnpm")
        manifest = _read_json(resolved / "package.json")
        if not isinstance(manifest, dict) or manifest.get("name") != name:
            raise UpdateError(f"the staged dependency {name} has a mismatched manifest name")
        if manifest.get("version") != specs[name]:
            raise UpdateError(f"the staged dependency {name} has a mismatched manifest version")


def _commit_staged(
    *,
    project_dir: Path,
    modules_dir: Path,
    real_pnpm: Path,
    old_version: str,
    new_version: str,
    old_entry: Path,
    target: Path,
    prepared: Mapping[str, bytes],
    pins: Mapping[str, tuple[bytes, int]],
    stopped: object,
) -> tuple[InstalledBank, str | None]:
    link, old_raw = _top_level_link(project_dir)
    new_raw = f".pnpm/lmfpd@{new_version}/node_modules/{LMFPD_PACKAGE}"

    def _reverify_staged() -> None:
        if not link.is_symlink() or os.readlink(link) != old_raw:
            raise UpdateError("the installed detector link changed during the update")
        for name, (old_bytes, old_mode) in pins.items():
            path = project_dir / name
            if path.read_bytes() != old_bytes or stat.S_IMODE(path.stat().st_mode) != old_mode:
                raise UpdateError(f"{name} changed during the update")

    try:
        _raise_if_stopped(stopped)
        _reverify_staged()
        # No stop checks after this live-link swap: cancellation is deferred to completion.
        _atomic_symlink_replace(link, new_raw)
        _fsync_dir(modules_dir)
        for name in _UPDATE_PIN_NAMES:
            _write_atomic(project_dir / name, prepared[name], pins[name][1])
            _fsync_dir(project_dir)
        new_bank = installed_bank(target / "node_modules" / LMFPD_PACKAGE)
        if new_bank.version != new_version:
            raise UpdateError("the installed bank did not resolve to the new version")
    except BaseException as original:
        errors = [str(original)]
        try:
            current_raw = os.readlink(link) if link.is_symlink() else None
        except OSError as exc:
            current_raw = None
            errors.append(f"reading the detector link during rollback failed: {exc}")

        restored_link = current_raw == old_raw
        if current_raw == new_raw:
            try:
                _atomic_symlink_replace(link, old_raw)
                restored_link = link.is_symlink() and os.readlink(link) == old_raw
                if not restored_link:
                    errors.append("the detector link did not return to its previous target")
                else:
                    _fsync_dir(modules_dir)
            except BaseException as exc:
                errors.append(f"restoring the detector link failed: {exc}")
                restored_link = False
        elif current_raw != old_raw:
            errors.append("the detector link has an unexpected target; it was left untouched")

        restored_pins = True
        for name, (old_bytes, mode) in pins.items():
            path = project_dir / name
            try:
                info = path.stat()
                if path.read_bytes() == old_bytes and stat.S_IMODE(info.st_mode) == mode:
                    continue
                _write_atomic(path, old_bytes, mode)
                if path.read_bytes() != old_bytes or stat.S_IMODE(path.stat().st_mode) != mode:
                    raise OSError("restored contents or mode did not verify")
                _fsync_dir(project_dir)
            except BaseException as exc:
                restored_pins = False
                errors.append(f"restoring {name} failed: {exc}")

        removed_target = not target.exists()
        if restored_link and restored_pins and target.exists():
            try:
                shutil.rmtree(target)
                removed_target = not target.exists()
                if not removed_target:
                    errors.append(f"the staged target remains at {target}")
            except OSError as exc:
                removed_target = False
                errors.append(f"removing the staged target {target} failed: {exc}")

        if restored_link and restored_pins and removed_target and old_entry.is_dir():
            errors.append("the previous version and pin files were restored")
        else:
            errors.append(
                f"rollback is incomplete; inspect {link}, {old_entry}, {target}, and the pin files"
            )
        raise UpdateError(" | ".join(errors)) from original

    try:
        shutil.rmtree(old_entry)
        _fsync_dir(real_pnpm)
        entries = [e.name for e in real_pnpm.iterdir() if e.name.startswith(f"{LMFPD_PACKAGE}@")]
    except OSError as exc:
        return new_bank, (
            f"the old detector entry {old_entry} could not be removed; version {new_version} is live: {exc}. "
            "Inspect the pnpm store and run pnpm install in llm-model-tester/ to refresh the lockfile."
        )
    if entries != [f"lmfpd@{new_version}"]:
        return new_bank, (
            "the new version is live, but unexpected lmfpd entries remain in "
            f"{real_pnpm}: {', '.join(entries)}. Remove stale entries manually and run "
            "pnpm install in llm-model-tester/ to refresh the lockfile."
        )
    _fsync_dir(project_dir)
    return new_bank, None


def install_package(
    extracted: Path,
    *,
    project_dir: Path = PROJECT_DIR,
    expected_version: str | None = None,
    emit: Callable[[UpdateProgress], None] | None = None,
    stopped: object = None,
) -> tuple[InstalledBank, str | None]:
    """Verified full-package pnpm-layout replacement under a nonblocking advisory lock."""
    _raise_if_stopped(stopped)
    project_dir = Path(project_dir)
    modules_dir = project_dir / "node_modules"
    if not modules_dir.is_dir():
        raise UpdateError(f"the node_modules directory is missing: {modules_dir}")
    lock = _AdvisoryLock(_lock_path(project_dir))
    lock.acquire()
    real_pnpm = modules_dir / ".pnpm"
    target: Path | None = None
    staging: Path | None = None
    renamed = False
    try:
        _raise_if_stopped(stopped)
        new_bank = verify_extracted(extracted, expected_version=expected_version)
        new_version = new_bank.version
        old_version, old_entry, old_modules = _live_installed_version(project_dir)
        if not update_available(old_version, new_version):
            return installed_bank(old_entry / "node_modules" / LMFPD_PACKAGE), None
        target = real_pnpm / f"lmfpd@{new_version}"
        staging = real_pnpm / f"{_STALE_PREFIX}{new_version}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        offenders = [
            p for p in _stale_offender_paths(project_dir, real_pnpm, modules_dir)
            if p != old_entry
            and p != _lock_path(project_dir)
        ]
        if offenders:
            raise UpdateError("refusing to run: pre-existing paths " + ", ".join(str(p) for p in offenders))
        pins = _read_pins(project_dir)
        prepared = _prepare_pins(project_dir, pins, old_version, new_version)
        old_deps = _dependency_map(_read_json(old_modules / LMFPD_PACKAGE / "package.json"), "the installed entry")
        new_deps = _dependency_map(_read_json(extracted / "package.json"), "the extracted package")
        _validate_new_dependencies(old_deps, new_deps, new_version)
        dep_links = _dependency_links(old_modules, real_pnpm, old_deps)
        _raise_if_stopped(stopped)
        if emit is not None:
            emit(UpdateProgress("installing", message=f"staging {new_version}"))
        try:
            _raise_if_stopped(stopped)
            staging_pkgs = staging / "node_modules" / LMFPD_PACKAGE
            _copy_package_tree(extracted, staging_pkgs, stopped)
            verify_extracted(staging_pkgs, expected_version=new_version)
            _staged_dependency_links(staging / "node_modules", dep_links, old_deps, real_pnpm)
            os.rename(staging, target)
            renamed = True
            _fsync_dir(real_pnpm)
            _run_smoke(target, stopped)
            staged_bank = installed_bank(target / "node_modules" / LMFPD_PACKAGE)
            if staged_bank.version != new_version:
                raise UpdateError("the staged bank did not resolve to the new version")
            _raise_if_stopped(stopped)
            if emit is not None:
                emit(UpdateProgress("installing", message=f"committing {new_version}"))
        except BaseException as original:
            owned = target if renamed else staging
            try:
                if owned is not None and owned.exists():
                    shutil.rmtree(owned)
            except OSError as cleanup_error:
                raise UpdateError(
                    f"{original}; the staged update path {owned} could not be removed: {cleanup_error}"
                ) from original
            raise
        new_bank, warning = _commit_staged(
            project_dir=project_dir,
            modules_dir=modules_dir,
            real_pnpm=real_pnpm,
            new_version=new_version,
            old_version=old_version,
            old_entry=old_entry,
            target=target,
            prepared=prepared,
            pins=pins,
            stopped=stopped,
        )
        if emit is not None:
            emit(UpdateProgress("installing", percent=100, message=f"installed {new_bank.version}"))
        return new_bank, warning
    finally:
        if not renamed and staging is not None:
            with contextlib.suppress(OSError):
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
        lock.release()




def _default_client_factory() -> httpx.Client:
    return httpx.Client(
        follow_redirects=False,
        timeout=httpx.Timeout(1, connect=1.0, read=1.0, write=1.0, pool=1.0),
    )


def _package_dir_for(project_dir: Path) -> Path:
    return Path(project_dir) / "node_modules" / LMFPD_PACKAGE


def _default_run_check(
    client: httpx.Client,
    *,
    package_dir: Path,
    stopped: Callable[[], bool],
) -> UpdateCheck:
    return check_for_update(client, package_dir=package_dir, stopped=lambda: stopped())


class FingerprintBankUpdateSession:
    """One-shot background updater: one check or one complete update per session."""

    def __init__(
        self,
        emit: Callable[[UpdateProgress], None],
        *,
        client_factory: Callable[[], httpx.Client] | None = None,
        project_dir: Path = PROJECT_DIR,
        run_check: Callable[..., UpdateCheck] | None = None,
        run_install: Callable[..., tuple[InstalledBank, str | None]] | None = None,
    ) -> None:
        self._emit = emit
        self._client_factory = client_factory if client_factory is not None else _default_client_factory
        self._project_dir = Path(project_dir)
        self._run_check = run_check
        self._run_install = run_install
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._terminal_emitted = False
        self._client: httpx.Client | None = None
        self._temp_dir: str | None = None

    @property
    def running(self) -> bool:
        with self._state_lock:
            return (
                self._thread is not None
                and self._thread.is_alive()
                and not self._terminal_emitted
            )

    def check_only(self, skip_reason: str | None = None) -> None:
        self._begin_operation(self._check_operation, skip_reason)

    def update_now(self) -> None:
        self._begin_operation(self._update_operation, None)

    def stop(self) -> None:
        self._stop_event.set()

    def _begin_operation(self, work: Callable[[str | None], None], skip_reason: str | None) -> None:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("the fingerprint bank update session is already running")
            if self._terminal_emitted:
                raise RuntimeError("the fingerprint bank update session already finished")
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_operation, args=(work, skip_reason), daemon=True
            )
            self._thread.start()

    def _run_operation(self, work: Callable[[str | None], None], skip_reason: str | None) -> None:
        try:
            work(skip_reason)
        except Exception as exc:
            self._emit_terminal(UpdateProgress(
                "failed", message=f"the update worker stopped unexpectedly: {exc}",
            ))

    def _new_client(self) -> httpx.Client:
        client = self._client_factory()
        with self._state_lock:
            self._client = client
        return client

    def _new_temp_dir(self) -> Path:
        work = Path(tempfile.mkdtemp(prefix=f"{_STALE_PREFIX}work-"))
        with self._state_lock:
            self._temp_dir = str(work)
        return work

    def _emit_progress(self, progress: UpdateProgress) -> None:
        if progress.kind in ("done", "current", "failed", "cleanup_failed"):
            self._emit_terminal(progress)
            return
        with contextlib.suppress(Exception):
            self._emit(progress)

    def _emit_terminal(self, progress: UpdateProgress) -> None:
        with self._state_lock:
            if self._terminal_emitted:
                return
        cleanup_errors = self._cleanup_work()
        if cleanup_errors:
            cleanup_message = "Cleanup failed: " + "; ".join(cleanup_errors)
            message = f"{progress.message}; {cleanup_message}" if progress.message else cleanup_message
            progress = replace(progress, kind="cleanup_failed", message=message)
        with self._state_lock:
            if self._terminal_emitted:
                return
            self._terminal_emitted = True
        with contextlib.suppress(Exception):
            self._emit(progress)


    def _cleanup_work(self) -> list[str]:
        # Attempt all cleanup before the terminal event and report any residual state.
        with self._state_lock:
            client = self._client
            self._client = None
            work_dir = self._temp_dir
            self._temp_dir = None
        errors: list[str] = []
        if client is not None:
            try:
                client.close()
            except Exception as exc:
                errors.append(f"closing the update client failed: {exc}")
        if work_dir is not None:
            try:
                shutil.rmtree(work_dir)
            except FileNotFoundError:
                return errors
            except Exception as exc:
                errors.append(f"removing temporary update directory {work_dir} failed: {exc}")
        return errors

    def _bank(self) -> InstalledBank:
        return installed_bank(_package_dir_for(self._project_dir))

    def _stopped(self) -> bool:
        return self._stop_event.is_set()

    def _check_operation(self, skip_reason: str | None) -> None:
        bank = self._bank()
        base = dict(installed_version=bank.version, built_at=bank.built_at, models=bank.models)
        if skip_reason is not None:
            # No client is created and no remote work is attempted.
            self._emit_terminal(UpdateProgress(
                "failed", **base, message=f"Update unavailable: {skip_reason}",
            ))
            return
        self._emit_progress(UpdateProgress("checking", **base))
        client = self._new_client()
        if self._stopped():
            self._emit_terminal(UpdateProgress("failed", **base, message="the update check was stopped"))
            return
        try:
            if self._run_check is not None:
                check = self._run_check(client, package_dir=_package_dir_for(self._project_dir),
                                        stopped=self._stopped)
            else:
                check = _default_run_check(client, package_dir=_package_dir_for(self._project_dir),
                                           stopped=self._stopped)
        except Exception as exc:
            self._emit_terminal(UpdateProgress("failed", **base, message=str(exc)))
            return
        if check.error:
            self._emit_terminal(UpdateProgress(
                "failed", **base, latest_version=check.latest_version, message=check.error,
            ))
        elif check.has_update:
            self._emit_terminal(UpdateProgress(
                "available", **base, latest_version=check.latest_version,
                message=f"Version {check.latest_version} is available.",
            ))
        else:
            self._emit_terminal(UpdateProgress(
                "current", **base, latest_version=check.latest_version,
                message="The fingerprint library is up to date.",
            ))

    def _update_operation(self, _skip_reason: str | None) -> None:
        bank = self._bank()
        base = dict(installed_version=bank.version, built_at=bank.built_at, models=bank.models)
        self._emit_progress(UpdateProgress("checking", **base))
        client = self._new_client()
        if self._stopped():
            self._emit_terminal(UpdateProgress("failed", **base, message="the update was stopped"))
            return
        try:
            if self._run_install is not None:
                # The injected installer replaces the complete fetch/download/install operation.
                new_bank, warning = self._run_install(
                    client, project_dir=self._project_dir,
                    emit=self._emit_progress, stopped=self._stopped,
                )
                finished = self._finish_install(new_bank, warning, None)
                if not finished:
                    return
            else:
                self._default_update(client, bank, base)
        except UpdateError as exc:
            self._emit_terminal(UpdateProgress("failed", **base, message=str(exc)))
        except Exception as exc:
            self._emit_terminal(UpdateProgress("failed", **base, message=f"the update failed: {exc}"))

    def _finish_install(self, new_bank: InstalledBank, warning: str | None,
                       latest_version: str | None) -> bool:
        fields = dict(installed_version=new_bank.version, built_at=new_bank.built_at,
                      models=new_bank.models, latest_version=latest_version or new_bank.version)
        if warning:
            self._emit_terminal(UpdateProgress("cleanup_failed", **fields, message=warning))
        else:
            self._emit_terminal(UpdateProgress(
                "done", percent=100, **fields,
                message=(
                    f"Updated the fingerprint library to {new_bank.version}. "
                    "Run pnpm install in llm-model-tester/ once to refresh the lockfile; "
                    "until then the app uses the updated library directly."
                ),
            ))
        return True

    def _default_update(self, client: httpx.Client, bank: InstalledBank,
                       base: dict[str, object]) -> None:
        # Fresh metadata directly from the registry; a check/cache result is never
        # treated as update authorization.
        data = _fetch_metadata(client, stopped=self._stopped)
        meta = _parse_metadata(data)
        if version_key(bank.version) is None:
            raise UpdateError(
                f"the installed version {bank.version or '(unreadable)'} could not be parsed; "
                "run the update manually to recover"
            )
        if not update_available(bank.version, meta.version):
            self._emit_terminal(UpdateProgress(
                "current",
                installed_version=bank.version, latest_version=meta.version,
                built_at=bank.built_at, models=bank.models,
                message="The fingerprint library is up to date.",
            ))
            return

        def _download_progress(percent: int) -> None:
            self._emit_progress(UpdateProgress(
                "downloading", percent=percent,
                installed_version=bank.version, latest_version=meta.version,
            ))

        self._emit_progress(UpdateProgress(
            "downloading", percent=0,
            installed_version=bank.version, latest_version=meta.version,
        ))
        work = self._new_temp_dir()
        tarball = work / "package.tgz"
        download_tarball(
            client, meta.tarball, tarball,
            emit=_download_progress, stopped=self._stopped,
        )
        self._emit_progress(UpdateProgress(
            "verifying", installed_version=bank.version, latest_version=meta.version,
        ))
        verify_tarball(
            tarball, shasum=meta.shasum or None, integrity=meta.integrity or None,
            stopped=self._stopped,
        )
        extracted = work / "extracted"
        extracted.mkdir()
        extract_package(tarball, extracted, stopped=self._stopped)
        result = install_package(
            extracted,
            project_dir=self._project_dir,
            expected_version=meta.version,
            emit=self._emit_progress,
            stopped=self._stopped,
        )
        new_bank, warning = result
        self._finish_install(new_bank, warning, meta.version)
