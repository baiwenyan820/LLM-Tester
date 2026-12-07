from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .api import CHAT_COMPLETIONS, RESPONSES


PROJECT_DIR = Path(__file__).resolve().parent.parent
FPD_SCRIPT = PROJECT_DIR / "node_modules" / "lmfpd" / "bin" / "fpd.js"


@dataclass(frozen=True)
class DetectionConfig:
    rounds: int
    timeout_s: int
    protocol: str = CHAT_COMPLETIONS


@dataclass(frozen=True)
class Candidate:
    model: str
    display_name: str
    family_name: str
    score: float
    probability: float | None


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
    def auth_error(self) -> bool:
        return any(
            _status_prefix(error) in (401, 403)
            for round_ in self.rounds
            for _, error in round_.sample_errors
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
        if latest.label in ("Not like a language model reply", "Not a model reply"):
            return "No identified reply"
        return "Uncalibrated ranking"


@dataclass(frozen=True)
class DetectionProgress:
    kind: str
    model: str | None = None
    index: int | None = None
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
    return None


def build_command(
    config: DetectionConfig, output_path: Path | None = None
) -> list[str]:
    command = [
        "node", str(FPD_SCRIPT), "detect", "--api",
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
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env.update(BASE_URL=base_url, API_KEY=api_key, MODEL=model)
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


def _text(value: object, default: str = "") -> str:
    return value if isinstance(value, str) else default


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
            for index, model in enumerate(self.models, 1):
                if self.stopping:
                    reason = "stopped"
                    break
                self._current_model = model
                self._emit(DetectionProgress(
                    "model_started", model=model.replace(self._api_key, "[REDACTED]"),
                    index=index, total=total, completed=completed, rounds=self.config.rounds,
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
                    "model_finished", model=result.model, index=index, total=total,
                    completed=completed, rounds=self.config.rounds, result=result,
                ))
                if self.stopping or result.cancelled:
                    reason = "stopped"
                    break
                if result.auth_error:
                    reason = "auth"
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

    @staticmethod
    def _wait_for_exit(
        process: subprocess.Popen[str],
    ) -> tuple[str, str] | None:
        try:
            process.wait()
        except AttributeError:
            return process.communicate()
        return None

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
                encoding="utf-8", env=build_env(self.base_url, self._api_key, model),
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
                communicated = self._wait_for_exit(process)
                reader.join(timeout=1)
                stdout_pipe = getattr(process, "stdout", None)
                try:
                    stdout = stdout_pipe.read() if hasattr(stdout_pipe, "read") else ""
                except (OSError, ValueError):
                    stdout = ""
                if communicated is not None:
                    stdout = stdout or communicated[0]
                    stderr_lines = [communicated[1]] if communicated[1] else stderr_lines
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
