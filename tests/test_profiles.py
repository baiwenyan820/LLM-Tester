import json
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from llm_model_tester import profiles as profiles_module
from llm_model_tester.api import CHAT_COMPLETIONS, RESPONSES
from llm_model_tester.profiles import (
    LastConfig,
    Profile,
    SecretStore,
    SessionKeyStore,
    load_config,
    load_profiles,
    make_key_store,
    new_profile,
    save_config,
    save_profiles,
    validate_base_url,
)
from llm_model_tester.reasoning import (
    ReasoningOverride,
    ReasoningEligibility,
    endpoint_scope,
    lookup_reasoning_override,
    resolve_reasoning_target,
)
from llm_model_tester.api import DiscoveredModel


class ProfileFileTests(unittest.TestCase):
    def _path(self, root: str) -> Path:
        return Path(root) / "llm-model-tester" / "profiles.json"

    def test_new_profile(self) -> None:
        profile = new_profile()
        self.assertRegex(profile.id, r"^[0-9a-f]{32}$")
        self.assertEqual(profile.name, "New profile")
        self.assertEqual(profile.base_url, "")

    def test_round_trip_and_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            saved = [
                Profile("a" * 32, "Local llama.cpp", "http://127.0.0.1:8080/v1"),
                Profile("b" * 32, "Remote", "https://api.example.com/v1"),
            ]
            save_profiles(saved, path)

            loaded, warning = load_profiles(path)
            self.assertIsNone(warning)
            self.assertEqual(loaded, saved)

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(set(data), {"version", "profiles"})
            self.assertEqual(data["version"], 1)
            self.assertEqual(
                data["profiles"],
                [
                    {
                        "id": "a" * 32,
                        "name": "Local llama.cpp",
                        "base_url": "http://127.0.0.1:8080/v1",
                        "protocol": "chat-completions",
                    },
                    {
                        "id": "b" * 32,
                        "name": "Remote",
                        "base_url": "https://api.example.com/v1",
                        "protocol": "chat-completions",
                    },
                ],
            )
            self.assertEqual(path.read_bytes()[-1:], b"\n")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)

    def test_protocol_defaults_and_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "profiles": [
                            {
                                "id": "a" * 32,
                                "name": "Legacy",
                                "base_url": "https://legacy.test/v1",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loaded, warning = load_profiles(path)
            self.assertIsNone(warning)
            self.assertEqual(
                loaded,
                [Profile("a" * 32, "Legacy", "https://legacy.test/v1", CHAT_COMPLETIONS)],
            )

            path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "profiles": [
                            {
                                "id": "a" * 32,
                                "name": "Bad protocol",
                                "base_url": "https://bad.test/v1",
                                "protocol": 7,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loaded, warning = load_profiles(path)
            self.assertIsNone(warning)
            self.assertEqual(loaded[0].protocol, CHAT_COMPLETIONS)

            responses = Profile(
                "b" * 32, "Responses", "https://responses.test/v1", RESPONSES
            )
            save_profiles([responses], path)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["profiles"][0]["protocol"], RESPONSES)
            self.assertEqual(load_profiles(path), ([responses], None))

    def test_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            loaded, warning = load_profiles(self._path(root))
            self.assertEqual(loaded, [])
            self.assertIsNone(warning)

    def test_unknown_fields_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "extra": True,
                        "profiles": [
                            {
                                "id": "c" * 32,
                                "name": "Kept",
                                "base_url": "https://example.com/v1",
                                "api_key": "must-not-matter",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            loaded, warning = load_profiles(path)
            self.assertIsNone(warning)
            self.assertEqual(
                loaded, [Profile("c" * 32, "Kept", "https://example.com/v1")]
            )
            self.assertEqual(list(path.parent.glob("*.corrupt-*")), [])

    def test_corrupt_files_are_backed_up(self) -> None:
        cases = {
            "invalid json": b'{"version": 1, "profiles": [',
            "wrong version": json.dumps({"version": 2, "profiles": []}).encode(),
            "wrong shape": json.dumps(
                {"version": 1, "profiles": [{"id": 1, "name": "x", "base_url": "y"}]}
            ).encode(),
            "not an object": b"[]",
            "invalid utf-8": b'{"version": 1, "profiles": [], "name": "\xff"}',
        }
        for label, original in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as root:
                path = self._path(root)
                path.parent.mkdir(parents=True)
                path.write_bytes(original)

                loaded, warning = load_profiles(path)

                self.assertEqual(loaded, [])
                self.assertFalse(path.exists())
                backups = list(path.parent.glob("profiles.json.corrupt-*"))
                self.assertEqual(len(backups), 1)
                self.assertEqual(backups[0].read_bytes(), original)
                self.assertEqual(
                    warning,
                    f"Profiles file was corrupt; backed up to {backups[0]}.",
                )

    def test_load_os_error_propagates(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(IsADirectoryError):
                load_profiles(Path(root))

    def test_save_os_error_propagates_and_keeps_old_file(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            save_profiles([Profile("a" * 32, "Old", "http://old.example/v1")], path)
            original = path.read_bytes()

            with mock.patch.object(
                profiles_module.os, "replace", side_effect=OSError("replace failed")
            ):
                with self.assertRaises(OSError):
                    save_profiles(
                        [Profile("b" * 32, "New", "http://new.example/v1")], path
                    )

            self.assertEqual(path.read_bytes(), original)
            self.assertEqual([entry.name for entry in path.parent.iterdir()], [path.name])


class LastConfigTests(unittest.TestCase):
    def _path(self, root: str) -> Path:
        return Path(root) / "llm-model-tester" / "config.json"

    def test_missing_file_uses_defaults(self) -> None:
        self.assertEqual(LastConfig().test_type, "fingerprints")
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(load_config(self._path(root)), LastConfig())

    def test_round_trip_and_permissions(self) -> None:
        config = LastConfig(
            profile_id="a" * 32,
            prompt="Name three kinds of clouds.",
            runs=3,
            max_tokens=128,
            stall_timeout_s=30,
            max_duration_s=120,
            request_usage=False,
            test_type="fingerprints",
            rounds=4,
            detection_timeout_s=90,
            selected_models=("model-b", "model-a", "model-b"),
        )
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            save_config(config, path)

            self.assertEqual(load_config(path), config)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], 2)
            self.assertEqual(data["selected_models"], ["model-b", "model-a", "model-b"])
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
            self.assertEqual(path.read_bytes()[-1:], b"\n")

    def test_explicit_latency_is_restored(self) -> None:
        config = LastConfig(
            test_type="latency",
            prompt="Kept prompt",
            runs=3,
            selected_models=("model-a",),
        )
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            save_config(config, path)

            self.assertEqual(load_config(path), config)

    def test_invalid_test_type_uses_fingerprints_and_keeps_other_fields(self) -> None:
        for mode in ("unknown", "", None, 1, True, ["latency"]):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                path = self._path(root)
                path.parent.mkdir(parents=True)
                path.write_text(
                    json.dumps({"version": 1, "test_type": mode, "prompt": "Kept"}),
                    encoding="utf-8",
                )

                self.assertEqual(
                    load_config(path), LastConfig(test_type="fingerprints", prompt="Kept")
                )

    def test_corrupt_or_non_object_files_use_defaults(self) -> None:
        cases = (
            b'{"version": 1',
            b"[]",
            b'"string"',
            b"null",
            b"\xff",
        )
        for original in cases:
            with self.subTest(original=original), tempfile.TemporaryDirectory() as root:
                path = self._path(root)
                path.parent.mkdir(parents=True)
                path.write_bytes(original)
                self.assertEqual(load_config(path), LastConfig())

    def test_malformed_fields_fall_back_independently(self) -> None:
        payload = {
            "version": 1,
            "profile_id": 7,
            "prompt": ["not", "text"],
            "runs": True,
            "max_tokens": "256",
            "stall_timeout_s": 1.5,
            "max_duration_s": None,
            "request_usage": 1,
            "test_type": "unknown",
            "rounds": -2,
            "detection_timeout_s": 0,
            "selected_models": ["kept", 3],
            "unknown": "ignored",
        }
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(payload), encoding="utf-8")

            loaded = load_config(path)

            self.assertEqual(
                loaded, replace(LastConfig(), rounds=-2, detection_timeout_s=0)
            )

    def test_missing_fields_use_defaults_and_unknown_fields_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps({"version": 1, "prompt": "Kept", "extra": True}),
                encoding="utf-8",
            )

            self.assertEqual(load_config(path), replace(LastConfig(), prompt="Kept"))

    def test_save_os_error_propagates_and_keeps_old_file(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            save_config(LastConfig(prompt="Old"), path)
            original = path.read_bytes()

            with mock.patch.object(
                profiles_module.os, "replace", side_effect=OSError("replace failed")
            ):
                with self.assertRaises(OSError):
                    save_config(LastConfig(prompt="New"), path)

            self.assertEqual(path.read_bytes(), original)
            self.assertEqual([entry.name for entry in path.parent.iterdir()], [path.name])

    def test_reasoning_round_trip_scope_and_permissions(self) -> None:
        override = ReasoningOverride(
            "profile-a", endpoint_scope("https://example.test/v1"), CHAT_COMPLETIONS,
            "model-a", '{"reasoning":{"effort":"none"}}', '{"reasoning":{"effort":"high"}}',
        )
        config = LastConfig(
            test_type="reasoning", reasoning_max_tokens=8192, reasoning_timeout_s=180,
            reasoning_overrides=(override,),
        )
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            save_config(config, path)
            self.assertEqual(load_config(path), config)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["version"], 2)
            self.assertEqual(saved["reasoning_overrides"], [asdict(override)])
            self.assertNotIn("reasoning_declarations", saved)
            self.assertNotIn("source_note", path.read_text())
            self.assertNotIn("https://example.test", path.read_text())
            self.assertNotIn("results", saved)
            self.assertNotIn("reasoning_variants", saved)
            self.assertEqual(saved["reasoning_sweep"], True)

    def test_reasoning_sweep_bool_round_trip(self) -> None:
        for sweep in (True, False):
            with self.subTest(sweep=sweep), tempfile.TemporaryDirectory() as root:
                path = self._path(root)
                config = LastConfig(reasoning_sweep=sweep, prompt="Keep prompt")
                save_config(config, path)
                self.assertEqual(load_config(path), config)
                self.assertIs(json.loads(path.read_text())["reasoning_sweep"], sweep)

    def test_reasoning_sweep_missing_and_malformed_values_restore_true(self) -> None:
        for setting in ({}, *({"reasoning_sweep": value} for value in (None, 0, 1, 1.5, "false", [], {}))):
            with self.subTest(setting=setting), tempfile.TemporaryDirectory() as root:
                path = self._path(root)
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(dict(setting, prompt="Kept", reasoning_timeout_s=600)))
                loaded = load_config(path)
                self.assertIs(loaded.reasoning_sweep, True)
                self.assertEqual(loaded.prompt, "Kept")
                self.assertEqual(loaded.reasoning_timeout_s, 600)

    def test_reasoning_limits_fall_back_independently(self) -> None:
        for value in (None, True, "100", 1.5, -1, 0, 32769):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as root:
                path = self._path(root)
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"reasoning_max_tokens": value, "reasoning_timeout_s": 600}))
                loaded = load_config(path)
                self.assertEqual(loaded.reasoning_max_tokens, 4096)
                self.assertEqual(loaded.reasoning_timeout_s, 600)
        for value in (None, False, "120", 1.5, -1, 4, 601):
            with self.subTest(timeout=value), tempfile.TemporaryDirectory() as root:
                path = self._path(root)
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"reasoning_max_tokens": 1, "reasoning_timeout_s": value}))
                loaded = load_config(path)
                self.assertEqual(loaded.reasoning_max_tokens, 1)
                self.assertEqual(loaded.reasoning_timeout_s, 120)

    def test_invalid_legacy_and_current_controls_remain_visible_and_resettable(self) -> None:
        override = ReasoningOverride(
            "profile-a", endpoint_scope("https://example.test/v1"), CHAT_COMPLETIONS,
            "model-a", '{"reasoning":{"effort":"low"}}', '{"reasoning":{"effort":"high"}}',
        )
        for version, key in ((1, "reasoning_declarations"), (2, "reasoning_overrides")):
            entry = dict(asdict(override), source_note="Ignored legacy source")
            bad_types = dict(entry, model="bad-types", off_json=7)
            malformed_scope = dict(entry, endpoint_scope="not-a-digest")
            with self.subTest(version=version), tempfile.TemporaryDirectory() as root:
                path = self._path(root)
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"version": version, key: [entry, bad_types, malformed_scope, None]}))
                loaded = load_config(path).reasoning_overrides
                self.assertEqual(len(loaded), 2)
                self.assertEqual(loaded[0], override)
                self.assertEqual((loaded[1].off_json, loaded[1].on_json), ("", ""))
                for item in loaded:
                    result = resolve_reasoning_target(DiscoveredModel(item.model), item, protocol=CHAT_COMPLETIONS)
                    self.assertIsNone(result.target)
                    self.assertEqual(result.status, "invalid")
                    reset = resolve_reasoning_target(DiscoveredModel(item.model), None, protocol=CHAT_COMPLETIONS)
                    self.assertIsNotNone(reset.target)

    def test_duplicate_overrides_preserve_multiplicity_and_block_only_in_exact_scope(self) -> None:
        override = ReasoningOverride(
            "profile-a", endpoint_scope("https://example.test/v1"), CHAT_COMPLETIONS,
            "model-a", '{"enable_thinking":false}', '{"enable_thinking":true}',
        )
        different = replace(override, off_json='{"thinking":{"type":"disabled"}}', on_json='{"thinking":{"type":"enabled"}}')
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            save_config(LastConfig(reasoning_overrides=(override, override, different)), path)
            loaded = load_config(path).reasoning_overrides
            self.assertEqual(loaded, (override, override, different))
            scope = {name: getattr(override, name) for name in ("profile_id", "endpoint_scope", "protocol", "model")}
            for overrides in (loaded, (override, override)):
                result = lookup_reasoning_override(overrides, **scope)
                self.assertIsInstance(result, ReasoningEligibility)
                self.assertEqual((result.status, result.reason), ("invalid", "Duplicate reasoning overrides"))
            for field, value in (("profile_id", "profile-b"), ("endpoint_scope", endpoint_scope("https://other.test/v1")), ("protocol", RESPONSES), ("model", "model-b")):
                with self.subTest(field=field):
                    self.assertIsNone(lookup_reasoning_override(loaded, **dict(scope, **{field: value})))
            self.assertEqual(lookup_reasoning_override((override,), **scope), override)

    def test_reasoning_save_failure_keeps_prior_bytes_and_other_settings(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            config = LastConfig(prompt="Keep speed prompt", reasoning_max_tokens=4096)
            save_config(config, path)
            before = path.read_bytes()
            with mock.patch.object(profiles_module.os, "replace", side_effect=OSError("disk unavailable")):
                with self.assertRaisesRegex(OSError, "disk unavailable"):
                    save_config(replace(config, reasoning_max_tokens=1), path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(load_config(path), config)

    def test_legacy_controls_migrate_canonically_without_source_note(self) -> None:
        override = ReasoningOverride(
            "profile-a", endpoint_scope("https://example.test/v1/"), CHAT_COMPLETIONS,
            "model-a", ' { "enable_thinking" : false } ', ' { "enable_thinking" : true } ',
        )
        with tempfile.TemporaryDirectory() as root:
            path = self._path(root)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"version": 1, "prompt": "Keep prompt", "reasoning_declarations": [dict(asdict(override), source_note=7)]}))
            loaded = load_config(path)
            self.assertEqual(loaded.prompt, "Keep prompt")
            self.assertEqual(loaded.reasoning_max_tokens, 4096)
            self.assertEqual(loaded.reasoning_timeout_s, 120)
            self.assertEqual(loaded.reasoning_overrides[0].off_json, '{"enable_thinking":false}')
            self.assertEqual(loaded.reasoning_overrides[0].on_json, '{"enable_thinking":true}')
            save_config(loaded, path)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["version"], 2)
            self.assertNotIn("reasoning_declarations", saved)
            self.assertNotIn("source_note", path.read_text())
            self.assertEqual(load_config(path), loaded)

    def test_unsupported_config_versions_do_not_restore_settings(self) -> None:
        for version in (0, 3, -1, True, "2", None):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as root:
                path = self._path(root)
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"version": version, "prompt": "Must not restore"}))
                self.assertEqual(load_config(path), LastConfig())


class ValidateBaseUrlTests(unittest.TestCase):
    def test_accepts_http_and_https(self) -> None:
        self.assertIsNone(validate_base_url("http://127.0.0.1:8080/v1"))
        self.assertIsNone(validate_base_url("https://api.example.com/v1"))
        self.assertIsNone(validate_base_url("  https://api.example.com/v1  "))

    def test_rejects_empty(self) -> None:
        self.assertEqual(validate_base_url(""), "Base URL is required.")
        self.assertEqual(validate_base_url("   "), "Base URL is required.")

    def test_rejects_unsupported_or_hostless_urls(self) -> None:
        expected = "Base URL must start with http:// or https:// and include a host."
        for value in ("ftp://example.com/v1", "http://", "example.com/v1", "://host"):
            with self.subTest(value):
                self.assertEqual(validate_base_url(value), expected)


class SessionKeyStoreTests(unittest.TestCase):
    def test_set_get_clear_round_trip(self) -> None:
        store = SessionKeyStore()
        self.assertIsNone(store.get("profile-a"))

        store.set("profile-a", "LLM Model Tester: A", "secret-a")
        store.set("profile-b", "LLM Model Tester: B", "secret-b")
        self.assertEqual(store.get("profile-a"), "secret-a")
        self.assertEqual(store.get("profile-b"), "secret-b")

        store.set("profile-a", "LLM Model Tester: A", "secret-a2")
        self.assertEqual(store.get("profile-a"), "secret-a2")

        store.clear("profile-a")
        self.assertIsNone(store.get("profile-a"))
        store.clear("profile-a")
        self.assertIsNone(store.get("profile-a"))


class KeyMutationQueueTests(unittest.TestCase):
    def test_clear_runs_after_in_flight_save(self) -> None:
        calls: list[str] = []
        calls_lock = threading.Lock()

        class BlockingStore(SessionKeyStore):
            def __init__(self) -> None:
                super().__init__()
                self.save_started = threading.Event()
                self.release_save = threading.Event()

            def set(self, profile_id: str, label: str, secret: str) -> None:
                with calls_lock:
                    calls.append("set")
                self.save_started.set()
                if not self.release_save.wait(5):
                    raise TimeoutError("save was not released")
                super().set(profile_id, label, secret)

            def clear(self, profile_id: str) -> None:
                with calls_lock:
                    calls.append("clear")
                super().clear(profile_id)

        store = BlockingStore()
        saved: list[str] = []
        errors: list[str] = []
        mutations = profiles_module._KeyMutationQueue(
            lambda: store, saved.append, errors.append
        )
        mutations.set("profile-a", "LLM Model Tester: A", "secret-a")
        self.assertTrue(store.save_started.wait(5), "save did not start")
        mutations.clear("profile-a")
        store.release_save.set()

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with calls_lock:
                if len(calls) >= 2:
                    break
            time.sleep(0.01)

        self.assertEqual(calls, ["set", "clear"])
        self.assertIsNone(store.get("profile-a"))
        self.assertEqual(saved, ["profile-a"])
        self.assertEqual(errors, [])


class SecretStoreTests(unittest.TestCase):
    @staticmethod
    def _fake_secret() -> tuple[
        SimpleNamespace, dict[str, list[tuple[Any, ...]]], SimpleNamespace
    ]:
        calls: dict[str, list[tuple[Any, ...]]] = {
            "schema": [],
            "lookup": [],
            "store": [],
            "clear": [],
        }
        state = SimpleNamespace(lookup=None, store=True)

        class FakeSchema:
            @staticmethod
            def new(name: str, flags: Any, attributes: Any) -> str:
                calls["schema"].append((name, flags, attributes))
                return "schema"

        def lookup(schema: Any, attributes: Any, cancellable: Any) -> Any:
            calls["lookup"].append((schema, attributes, cancellable))
            return state.lookup

        def store(
            schema: Any,
            attributes: Any,
            collection: Any,
            label: Any,
            secret: Any,
            cancellable: Any,
        ) -> bool:
            calls["store"].append(
                (schema, attributes, collection, label, secret, cancellable)
            )
            return bool(state.store)

        def clear(schema: Any, attributes: Any, cancellable: Any) -> bool:
            calls["clear"].append((schema, attributes, cancellable))
            return True

        fake = SimpleNamespace(
            Schema=FakeSchema,
            SchemaFlags=SimpleNamespace(NONE=0),
            SchemaAttributeType=SimpleNamespace(STRING="string"),
            COLLECTION_DEFAULT="default",
            password_lookup_sync=lookup,
            password_store_sync=store,
            password_clear_sync=clear,
        )
        return fake, calls, state

    def test_schema_and_get(self) -> None:
        fake, calls, state = self._fake_secret()
        store = SecretStore(fake)
        self.assertEqual(
            calls["schema"],
            [
                (
                    "com.devbulk.LlmModelTester.Profile",
                    0,
                    {"profile_id": "string"},
                )
            ],
        )

        state.lookup = "top-secret"
        self.assertEqual(store.get("profile-a"), "top-secret")
        self.assertEqual(
            calls["lookup"], [("schema", {"profile_id": "profile-a"}, None)]
        )

        state.lookup = None
        self.assertIsNone(store.get("profile-a"))
        state.lookup = ""
        self.assertIsNone(store.get("profile-a"))

    def test_set_and_clear(self) -> None:
        fake, calls, state = self._fake_secret()
        store = SecretStore(fake)

        store.set("profile-a", "LLM Model Tester: Local", "sk-test")
        self.assertEqual(
            calls["store"],
            [
                (
                    "schema",
                    {"profile_id": "profile-a"},
                    "default",
                    "LLM Model Tester: Local",
                    "sk-test",
                    None,
                )
            ],
        )

        state.store = False
        with self.assertRaisesRegex(
            RuntimeError, r"^Secret service rejected the key\.$"
        ):
            store.set("profile-a", "LLM Model Tester: Local", "sk-test")

        store.clear("profile-a")
        store.clear("profile-a")
        self.assertEqual(
            calls["clear"],
            [("schema", {"profile_id": "profile-a"}, None)] * 2,
        )


class MakeKeyStoreTests(unittest.TestCase):
    def test_falls_back_to_session_store_without_gi(self) -> None:
        with mock.patch.dict(sys.modules, {"gi": None}):
            store = make_key_store()
        self.assertIsInstance(store, SessionKeyStore)

    def test_uses_real_secret_store_when_available(self) -> None:
        try:
            import gi

            gi.require_version("Secret", "1")
            from gi.repository import Secret
        except (ImportError, ValueError):
            self.skipTest("Secret typelib is unavailable")
        self.assertIsInstance(make_key_store(), SecretStore)

    def test_importing_module_does_not_import_gi(self) -> None:
        code = "import sys; import llm_model_tester.profiles; print('gi' in sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
