from __future__ import annotations

import base64
import fcntl
import gzip
import hashlib
import io
import json
import os
import stat
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx

from llm_model_tester import fingerprint
from llm_model_tester.fingerprint import (
    InstalledBank,
    UpdateCheck,
    UpdateError,
    UpdateProgress,
    check_for_update,
    download_tarball,
    extract_package,
    install_package,
    installed_bank,
    update_available,
    verify_extracted,
    verify_tarball,
    version_key,
)


OLD = "0.0.1796327400986"
NEW = "0.0.1797262339407"
DATE = "2026-12-03T19:16:16.149Z"
DEPS = {"ink": "7.1.1"}


def package_tree(root: Path, version: str, dependencies: dict[str, str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "bin").mkdir(exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    manifest = {"name": "lmfpd", "version": version, "dependencies": dependencies or {}}
    (root / "package.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    script = root / "bin" / "fpd.js"
    script.write_text("process.exit(0);\n", encoding="utf-8")
    script.chmod(0o755)
    (root / "data" / "unified_bank.json").write_text(
        json.dumps({"built_at": DATE, "models": ["a", "b"]}), encoding="utf-8"
    )
    (root / "data" / "shared_detector.bin").write_bytes(b"detector-data")
    (root / "data" / "tokenizer_bank.json").write_text("{}\n", encoding="utf-8")
    return root


def tar_gzip(entries: list[tuple[str, bytes, int | None, str | None]]) -> tuple[bytes, bytes]:
    """Create gzip-compressed tar members: name, data, mode, type (None means regular)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data, mode, kind in entries:
            member = tarfile.TarInfo(name)
            member.mode = 0o755 if mode is None else mode
            if kind == "dir":
                member.type = tarfile.DIRTYPE
                member.size = 0
                archive.addfile(member)
            elif kind == "symlink":
                member.type = tarfile.SYMTYPE
                member.linkname = "../../outside"
                member.size = 0
                archive.addfile(member)
            else:
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    decoded = raw.getvalue()
    return gzip.compress(decoded, mtime=0), decoded


def package_tarball(root: Path) -> tuple[bytes, bytes]:
    entries: list[tuple[str, bytes, int | None, str | None]] = [("package", b"", 0o755, "dir")]
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            entries.append((f"package/{relative}", b"", 0o755, "dir"))
        else:
            mode = stat.S_IMODE(path.stat().st_mode)
            entries.append((f"package/{relative}", path.read_bytes(), mode, None))
    return tar_gzip(entries)


def sri(data: bytes) -> str:
    return "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode("ascii")


def latest_metadata(version: str = NEW, *, tarball: str | None = None,
                    body: bytes = b"package") -> dict[str, object]:
    return {
        "name": "lmfpd",
        "version": version,
        "dist": {
            "tarball": tarball or "https://registry.npmjs.org/lmfpd/-/lmfpd.tgz",
            "shasum": hashlib.sha1(body).hexdigest(),
            "integrity": sri(body),
            "unpackedSize": 128,
        },
    }


def mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def pnpm_project(root: Path, version: str = OLD, dependencies: dict[str, str] | None = None) -> Path:
    dependencies = dict(DEPS if dependencies is None else dependencies)
    project = root / "project"
    modules = project / "node_modules"
    pnpm = modules / ".pnpm"
    old_entry = pnpm / f"lmfpd@{version}"
    old_modules = old_entry / "node_modules"
    package_tree(old_modules / "lmfpd", version, dependencies)
    modules.mkdir(parents=True, exist_ok=True)
    (modules / "lmfpd").symlink_to(f".pnpm/lmfpd@{version}/node_modules/lmfpd")

    for name, spec in dependencies.items():
        peer_suffix = "_react@19.3.0" if name == "ink" else ""
        dependency_root = pnpm / f"{name}@{spec}{peer_suffix}" / "node_modules" / name
        dependency_root.mkdir(parents=True, exist_ok=True)
        (dependency_root / "package.json").write_text(
            json.dumps({"name": name, "version": spec}) + "\n", encoding="utf-8"
        )
        link = old_modules / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(dependency_root, link.parent))

    (project / "package.json").write_text(
        json.dumps({"name": "fixture", "private": True, "dependencies": {"lmfpd": version}}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    (project / "package.json").chmod(0o640)
    (project / "pnpm-workspace.yaml").write_text(
        "minimumReleaseAgeExclude:\n  - lmfpd@" + version + "\n  - other@1.0.0\n",
        encoding="utf-8",
    )
    (project / "pnpm-workspace.yaml").chmod(0o600)
    (project / "pnpm-lock.yaml").write_text("lockfileVersion: '9.0'\n", encoding="utf-8")
    return project


def tree_snapshot(root: Path, *, exclude_lock: bool = False) -> dict[str, tuple[object, ...]]:
    snapshot: dict[str, tuple[object, ...]] = {}
    lock = root / "node_modules" / ".lmfpd-update.lock"
    for path in sorted(root.rglob("*")):
        if exclude_lock and path == lock:
            continue
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            snapshot[relative] = ("symlink", os.readlink(path))
        elif path.is_dir():
            snapshot[relative] = ("dir", stat.S_IMODE(path.stat().st_mode))
        else:
            snapshot[relative] = ("file", path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
    return snapshot


def session_package(project: Path, version: str = OLD) -> Path:
    package = project / "node_modules" / "lmfpd"
    package_tree(package, version)
    return package


class ByteChunks(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes], after_chunk=None) -> None:
        self.chunks = chunks
        self.after_chunk = after_chunk

    def __iter__(self):
        for index, chunk in enumerate(self.chunks):
            yield chunk
            if self.after_chunk is not None:
                self.after_chunk(index)

    def close(self) -> None:
        pass


class MetadataAndVersionTests(unittest.TestCase):
    def test_version_order_and_numeric_boundaries(self) -> None:
        self.assertEqual(version_key(OLD), (0, 0, 1796327400986))
        self.assertEqual(version_key(NEW), (0, 0, 1797262339407))
        self.assertEqual(version_key("1.2.9007199254740991"), (1, 2, 9007199254740991))
        self.assertIsNone(version_key("1.2.9007199254740992"))
        for invalid in ("1.2", "1.2.3-beta", "01.2.3", "1.2.3.4", "1.2.٣", "1.2.-1"):
            with self.subTest(invalid=invalid):
                self.assertIsNone(version_key(invalid))
        self.assertFalse(update_available(NEW, OLD))
        self.assertFalse(update_available("bad", NEW))
        self.assertTrue(update_available(OLD, NEW))

    def test_installed_bank_isolates_file_failures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package_tree(root, OLD)
            (root / "data" / "unified_bank.json").write_text("not json", encoding="utf-8")
            self.assertEqual(installed_bank(root), InstalledBank(OLD, "", 0))

    def test_metadata_fetch_validates_response_and_bounds(self) -> None:
        payload = {"name": "lmfpd", "version": NEW}
        client = mock_client(lambda request: httpx.Response(200, json=payload))
        try:
            self.assertEqual(fingerprint._fetch_metadata(client)["version"], NEW)
        finally:
            client.close()

        cases = (
            (httpx.Response(302, headers={"location": "https://registry.npmjs.org/lmfpd/latest"}), "HTTP 302"),
            (httpx.Response(500), "HTTP 500"),
            (httpx.Response(200, content=b"x" * (fingerprint._METADATA_BODY_LIMIT_BYTES + 1)), "large"),
            (httpx.Response(200, json=[]), "JSON object"),
            (httpx.Response(200, json={"name": "other", "version": NEW}), "not the lmfpd"),
            (httpx.Response(200, json={"name": "lmfpd", "version": "1.0.0-beta"}), "stable version"),
        )
        for response, message in cases:
            with self.subTest(message=message):
                client = mock_client(lambda request, response=response: response)
                try:
                    with self.assertRaisesRegex(UpdateError, message):
                        fingerprint._fetch_metadata(client)
                finally:
                    client.close()

    def test_metadata_fetch_respects_stop_and_deadline(self) -> None:
        client = mock_client(lambda request: httpx.Response(200, json={"name": "lmfpd", "version": NEW}))
        try:
            with self.assertRaisesRegex(UpdateError, "stopped"):
                fingerprint._fetch_metadata(client, stopped=True)
            with self.assertRaisesRegex(UpdateError, "time budget"):
                fingerprint._fetch_metadata(client, budget_s=0)
        finally:
            client.close()

    def test_check_cache_only_stores_success_and_current_has_no_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = package_tree(root / "package", OLD)
            cache_dir = root / "cache"
            requests: list[str] = []

            def handler(request):
                requests.append(str(request.url))
                return httpx.Response(200, json={"name": "lmfpd", "version": NEW})

            client = mock_client(handler)
            try:
                first = check_for_update(client, package_dir=package, cache_dir=cache_dir)
                second = check_for_update(client, package_dir=package, cache_dir=cache_dir)
            finally:
                client.close()
            self.assertTrue(first.has_update)
            self.assertIsNone(first.error)
            self.assertEqual(second, first)
            self.assertEqual(len(requests), 1)
            cache = json.loads((cache_dir / fingerprint.UPDATE_CACHE_NAME).read_text(encoding="utf-8"))
            self.assertEqual(cache["checked_for"], OLD)
            self.assertTrue(cache["success"])

            current_client = mock_client(
                lambda request: httpx.Response(200, json={"name": "lmfpd", "version": OLD})
            )
            try:
                current = check_for_update(
                    current_client, package_dir=package, cache_dir=root / "current-cache"
                )
            finally:
                current_client.close()
            self.assertFalse(current.has_update)
            self.assertIsNone(current.error)

    def test_check_ignores_future_stale_and_mismatched_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = package_tree(root / "package", OLD)
            cache_dir = root / "cache"
            cache_dir.mkdir()
            checked = 0

            def handler(request):
                nonlocal checked
                checked += 1
                return httpx.Response(200, json={"name": "lmfpd", "version": NEW})

            client = mock_client(handler)
            try:
                for timestamp, checked_for in (
                    (time.time() + 60, OLD),
                    (time.time() - fingerprint.UPDATE_CACHE_MAX_AGE_S, OLD),
                    (time.time(), "1.0.0"),
                ):
                    (cache_dir / fingerprint.UPDATE_CACHE_NAME).write_text(
                        json.dumps({"checked_at": timestamp, "checked_for": checked_for,
                                    "latest": NEW, "success": True}), encoding="utf-8"
                    )
                    result = check_for_update(client, package_dir=package, cache_dir=cache_dir)
                    self.assertTrue(result.has_update)
            finally:
                client.close()
            self.assertEqual(checked, 3)

    def test_cache_write_failure_does_not_discard_registry_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = package_tree(root / "package", OLD)
            cache_parent = root / "not-a-directory"
            cache_parent.write_text("file", encoding="utf-8")
            client = mock_client(lambda request: httpx.Response(200, json={"name": "lmfpd", "version": NEW}))
            try:
                result = check_for_update(client, package_dir=package, cache_dir=cache_parent)
            finally:
                client.close()
            self.assertTrue(result.has_update)
            self.assertIsNone(result.error)

    def test_metadata_parser_requires_registry_url_digests_and_exact_size(self) -> None:
        body = b"archive"
        valid = latest_metadata(body=body)
        self.assertEqual(fingerprint._parse_metadata(valid).version, NEW)
        invalid_dist = (
            None,
            {**valid["dist"], "tarball": "http://registry.npmjs.org/lmfpd/x.tgz"},
            {**valid["dist"], "tarball": "https://evil.example/lmfpd.tgz"},
            {**valid["dist"], "tarball": "https://user@registry.npmjs.org/lmfpd.tgz"},
            {**valid["dist"], "shasum": "bad"},
            {**valid["dist"], "integrity": "sha512-not-base64"},
            {**valid["dist"], "shasum": None, "integrity": None},
        )
        for dist in invalid_dist:
            with self.subTest(dist=dist):
                payload = dict(valid)
                payload["dist"] = dist
                with self.assertRaises(UpdateError):
                    fingerprint._parse_metadata(payload)
        for size in (True, -1, 1.5, "10", fingerprint._EXTRACT_PACKAGE_LIMIT_BYTES + 1):
            with self.subTest(size=size):
                payload = dict(valid)
                payload["dist"] = {**valid["dist"], "unpackedSize": size}
                with self.assertRaises(UpdateError):
                    fingerprint._parse_metadata(payload)
        maximum = dict(valid)
        maximum["dist"] = {**valid["dist"], "unpackedSize": fingerprint._EXTRACT_PACKAGE_LIMIT_BYTES}
        self.assertEqual(fingerprint._parse_metadata(maximum).unpacked_size,
                         fingerprint._EXTRACT_PACKAGE_LIMIT_BYTES)

    def test_download_streams_without_length_and_removes_partial_failures(self) -> None:
        body = b"abcdef"
        progress: list[int] = []
        with tempfile.TemporaryDirectory() as temporary:
            dest = Path(temporary) / "package.tgz"
            client = mock_client(lambda request: httpx.Response(200, stream=ByteChunks([body])))
            try:
                download_tarball(client, "https://registry.npmjs.org/lmfpd/pkg.tgz", dest,
                                 emit=progress.append)
            finally:
                client.close()
            self.assertEqual(dest.read_bytes(), body)
            self.assertEqual(progress, [])

            client = mock_client(lambda request: httpx.Response(200, stream=ByteChunks([body])))
            try:
                with self.assertRaisesRegex(UpdateError, "size limit"):
                    download_tarball(client, "https://registry.npmjs.org/lmfpd/pkg.tgz", dest, limit=3)
            finally:
                client.close()
            self.assertFalse(dest.exists())

    def test_download_checks_length_progress_redirects_and_stop(self) -> None:
        body = b"abc"
        progress: list[int] = []
        with tempfile.TemporaryDirectory() as temporary:
            dest = Path(temporary) / "tarball"
            client = mock_client(lambda request: httpx.Response(
                200, content=body, headers={"content-length": str(len(body))}
            ))
            try:
                download_tarball(client, "https://registry.npmjs.org/lmfpd/pkg.tgz", dest,
                                 emit=progress.append)
            finally:
                client.close()
            self.assertEqual(progress, [100])

            def redirect_handler(request):
                hop = int(request.url.params.get("hop", "0"))
                if hop < fingerprint._UPDATE_MAX_REDIRECTS:
                    return httpx.Response(302, headers={"location": f"/lmfpd/pkg.tgz?hop={hop + 1}"})
                return httpx.Response(200, content=body)

            client = mock_client(redirect_handler)
            try:
                download_tarball(client, "https://registry.npmjs.org/lmfpd/pkg.tgz?hop=0", dest)
            finally:
                client.close()
            self.assertEqual(dest.read_bytes(), body)

            client = mock_client(lambda request: httpx.Response(
                302, headers={"location": "https://evil.example/pkg.tgz"}
            ))
            try:
                with self.assertRaisesRegex(UpdateError, "exact registry"):
                    download_tarball(client, "https://registry.npmjs.org/lmfpd/pkg.tgz", dest)
            finally:
                client.close()
            self.assertFalse(dest.exists())

            stopped = threading.Event()
            stream = ByteChunks([b"first", b"second"], after_chunk=lambda index: stopped.set())
            client = mock_client(lambda request: httpx.Response(200, stream=stream))
            try:
                with self.assertRaisesRegex(UpdateError, "stopped"):
                    download_tarball(client, "https://registry.npmjs.org/lmfpd/pkg.tgz", dest,
                                     stopped=stopped)
            finally:
                client.close()
            self.assertFalse(dest.exists())

    def test_download_total_deadline_is_deterministic(self) -> None:
        class Clock:
            def __init__(self) -> None:
                self.values = iter((0.0, 0.5))

            def monotonic(self) -> float:
                return next(self.values)

        with tempfile.TemporaryDirectory() as temporary:
            dest = Path(temporary) / "tarball"
            client = mock_client(lambda request: httpx.Response(200, stream=ByteChunks([b"slow"])))
            try:
                with mock.patch.object(fingerprint, "time", Clock()):
                    with self.assertRaisesRegex(UpdateError, "time budget"):
                        download_tarball(client, "https://registry.npmjs.org/lmfpd/pkg.tgz", dest,
                                         timeout=0.1)
            finally:
                client.close()
            self.assertFalse(dest.exists())

    def test_tarball_verifies_sha1_sha512_and_every_supplied_digest(self) -> None:
        data = b"verified bytes"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "package.tgz"
            path.write_bytes(data)
            sha1 = hashlib.sha1(data).hexdigest()
            integrity = sri(data)
            verify_tarball(path, shasum=sha1)
            verify_tarball(path, integrity=integrity)
            verify_tarball(path, shasum=sha1, integrity=integrity)
            for kwargs in (
                {"shasum": "0" * 40, "integrity": integrity},
                {"shasum": sha1, "integrity": sri(b"other")},
                {"shasum": "bad", "integrity": integrity},
                {"shasum": None, "integrity": None},
            ):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(UpdateError):
                        verify_tarball(path, **kwargs)


class ArchiveTests(unittest.TestCase):
    def test_bounded_reader_allows_exact_cap_and_never_delivers_crossing_byte(self) -> None:
        exact = gzip.compress(b"abcd", mtime=0)
        with io.BytesIO(exact) as source:
            reader = fingerprint._BoundedGzipStream(source, 4)
            self.assertEqual(reader.read(), b"abcd")
            self.assertEqual(reader.read(), b"")
            reader.close()

        oversized = gzip.compress(b"abcde", mtime=0)
        with io.BytesIO(oversized) as source:
            reader = fingerprint._BoundedGzipStream(source, 4)
            with self.assertRaisesRegex(UpdateError, "decoded beyond"):
                reader.read()
            self.assertEqual(reader._delivered, 0)
            reader.close()

    def test_extracts_only_regular_package_files_and_normalizes_modes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = package_tree(root / "source", NEW)
            data, _decoded = package_tarball(package)
            tarball = root / "package.tgz"
            tarball.write_bytes(data)
            dest = root / "extracted"
            old_umask = os.umask(0o077)
            try:
                extract_package(tarball, dest)
            finally:
                os.umask(old_umask)
            self.assertEqual(verify_extracted(dest).version, NEW)
            self.assertEqual(stat.S_IMODE((dest / "bin" / "fpd.js").stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE((dest / "data").stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE((dest / "data" / "shared_detector.bin").stat().st_mode), 0o644)

    def test_extraction_rejects_paths_links_duplicates_members_and_size(self) -> None:
        bad_entries = (
            [("package/../escape", b"x", 0o644, None)],
            [("/package/file", b"x", 0o644, None)],
            [("outside/file", b"x", 0o644, None)],
            [("package/link", b"", 0o777, "symlink")],
            [("package/file", b"a", 0o644, None), ("package/file", b"b", 0o644, None)],
        )
        for entries in bad_entries:
            with self.subTest(entries=entries):
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    data, _ = tar_gzip(entries)
                    tarball = root / "bad.tgz"
                    tarball.write_bytes(data)
                    dest = root / "out"
                    with self.assertRaises(UpdateError):
                        extract_package(tarball, dest)
                    self.assertEqual(list(dest.iterdir()), [])

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, _ = tar_gzip([(f"package/{i}", b"x", 0o644, None) for i in range(3)])
            tarball = root / "many.tgz"
            tarball.write_bytes(data)
            with mock.patch.object(fingerprint, "_EXTRACT_MAX_MEMBERS", 2):
                with self.assertRaisesRegex(UpdateError, "too many"):
                    extract_package(tarball, root / "out")
            self.assertEqual(list((root / "out").iterdir()), [])

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, _ = tar_gzip([("package/big", b"12345", 0o644, None)])
            tarball = root / "big.tgz"
            tarball.write_bytes(data)
            with mock.patch.object(fingerprint, "_EXTRACT_PACKAGE_LIMIT_BYTES", 4):
                with self.assertRaisesRegex(UpdateError, "larger than the allowed limit"):
                    extract_package(tarball, root / "out")
            self.assertEqual(list((root / "out").iterdir()), [])

    def test_extraction_respects_decoded_limit_and_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, decoded = tar_gzip([("package/file", b"small", 0o644, None)])
            tarball = root / "package.tgz"
            tarball.write_bytes(data)
            with mock.patch.object(fingerprint, "_EXTRACT_DECODED_LIMIT_BYTES", len(decoded) - 1):
                with self.assertRaisesRegex(UpdateError, "decoded beyond"):
                    extract_package(tarball, root / "over")
            self.assertEqual(list((root / "over").iterdir()), [])
            with self.assertRaisesRegex(UpdateError, "stopped"):
                extract_package(tarball, root / "stopped", stopped=True)
            self.assertEqual(list((root / "stopped").iterdir()), [])

    def test_verify_extracted_checks_required_structure_and_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = package_tree(root / "package", NEW)
            self.assertEqual(verify_extracted(package, expected_version=NEW),
                             InstalledBank(NEW, DATE, 2))
            with self.assertRaisesRegex(UpdateError, "does not match"):
                verify_extracted(package, expected_version=OLD)
            (package / "data" / "shared_detector.bin").write_bytes(b"")
            with self.assertRaisesRegex(UpdateError, "empty shared detector"):
                verify_extracted(package)


class PnpmTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.project = pnpm_project(self.root)
        self.extracted = package_tree(self.root / "extracted", NEW, DEPS)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def install(self, *, stopped=None, emit=None):
        with mock.patch.object(fingerprint, "_which_node", return_value=None):
            return install_package(self.extracted, project_dir=self.project, expected_version=NEW,
                                   stopped=stopped, emit=emit)

    def test_success_preserves_pnpm_peer_link_and_pin_modes(self) -> None:
        old_modules = self.project / "node_modules" / ".pnpm" / f"lmfpd@{OLD}" / "node_modules"
        raw_dependency = os.readlink(old_modules / "ink")
        lockfile = (self.project / "pnpm-lock.yaml").read_bytes()
        bank, warning = self.install()
        self.assertEqual(bank, InstalledBank(NEW, DATE, 2))
        self.assertIsNone(warning)
        modules = self.project / "node_modules"
        self.assertEqual(os.readlink(modules / "lmfpd"), f".pnpm/lmfpd@{NEW}/node_modules/lmfpd")
        new_modules = modules / ".pnpm" / f"lmfpd@{NEW}" / "node_modules"
        self.assertEqual(os.readlink(new_modules / "ink"), raw_dependency)
        self.assertTrue((new_modules / "ink").resolve().is_relative_to((modules / ".pnpm").resolve()))
        self.assertFalse((modules / ".pnpm" / f"lmfpd@{OLD}").exists())
        self.assertEqual(
            sorted(path.name for path in (modules / ".pnpm").iterdir()
                   if path.name.startswith("lmfpd@")),
            [f"lmfpd@{NEW}"],
        )
        self.assertNotEqual((self.project / "package.json").read_bytes(), b"")
        self.assertIn(NEW.encode(), (self.project / "package.json").read_bytes())
        workspace = (self.project / "pnpm-workspace.yaml").read_text(encoding="utf-8")
        self.assertIn(f"lmfpd@{NEW}", workspace)
        self.assertEqual((self.project / "pnpm-lock.yaml").read_bytes(), lockfile)
        self.assertEqual(stat.S_IMODE((self.project / "package.json").stat().st_mode), 0o640)
        self.assertEqual(stat.S_IMODE((self.project / "pnpm-workspace.yaml").stat().st_mode), 0o600)
        self.assertFalse(any(path.name.startswith(fingerprint._STALE_PREFIX)
                             for path in (modules / ".pnpm").iterdir()))

    def test_equal_and_older_versions_are_noops_except_persistent_lock(self) -> None:
        for candidate in (OLD, "0.0.1796000000000"):
            with self.subTest(candidate=candidate):
                before = tree_snapshot(self.project, exclude_lock=True)
                older = package_tree(self.root / f"candidate-{candidate}", candidate, DEPS)
                with mock.patch.object(fingerprint, "_which_node", return_value=None):
                    bank, warning = install_package(older, project_dir=self.project)
                self.assertEqual(bank.version, OLD)
                self.assertIsNone(warning)
                self.assertEqual(tree_snapshot(self.project, exclude_lock=True), before)
                self.assertTrue((self.project / "node_modules" / ".lmfpd-update.lock").exists())

    def test_lock_contention_and_preexisting_stale_paths_refuse_safely(self) -> None:
        lock_path = self.project / "node_modules" / ".lmfpd-update.lock"
        lock_path.touch()
        descriptor = os.open(lock_path, os.O_RDWR)
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with self.assertRaisesRegex(UpdateError, "already running"):
                install_package(self.extracted, project_dir=self.project)
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

        stale = self.project / "node_modules" / ".pnpm" / ".lmfpd-update-leftover"
        stale.mkdir()
        with self.assertRaisesRegex(UpdateError, str(stale)):
            install_package(self.extracted, project_dir=self.project)
        self.assertTrue(stale.is_dir())

    def test_sibling_version_drift_is_rejected_before_live_mutation(self) -> None:
        dependency_manifest = (
            self.project / "node_modules" / ".pnpm" / "ink@7.1.1_react@19.3.0"
            / "node_modules" / "ink" / "package.json"
        )
        dependency_manifest.write_text(json.dumps({"name": "ink", "version": "7.1.2"}), encoding="utf-8")
        original_link = os.readlink(self.project / "node_modules" / "lmfpd")
        with self.assertRaisesRegex(UpdateError, "drifted"):
            install_package(self.extracted, project_dir=self.project)
        self.assertEqual(os.readlink(self.project / "node_modules" / "lmfpd"), original_link)
        self.assertFalse((self.project / "node_modules" / ".pnpm" / f"lmfpd@{NEW}").exists())

    def test_link_swap_and_pin_failures_restore_old_state(self) -> None:
        old_link = os.readlink(self.project / "node_modules" / "lmfpd")
        old_package = (self.project / "package.json").read_bytes()
        old_workspace = (self.project / "pnpm-workspace.yaml").read_bytes()
        real_replace = fingerprint._atomic_symlink_replace
        calls = 0

        def fail_link_once(link, target):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("injected link failure")
            real_replace(link, target)

        with mock.patch.object(fingerprint, "_atomic_symlink_replace", side_effect=fail_link_once):
            with self.assertRaisesRegex(UpdateError, "injected link failure"):
                self.install()
        self.assertEqual(os.readlink(self.project / "node_modules" / "lmfpd"), old_link)
        self.assertFalse((self.project / "node_modules" / ".pnpm" / f"lmfpd@{NEW}").exists())

        real_write = fingerprint._write_atomic
        writes = 0

        def fail_second_pin(path, data, mode):
            nonlocal writes
            writes += 1
            if writes == 2:
                raise OSError("injected pin failure")
            real_write(path, data, mode)

        with mock.patch.object(fingerprint, "_write_atomic", side_effect=fail_second_pin):
            with self.assertRaisesRegex(UpdateError, "previous version and pin files were restored"):
                self.install()
        self.assertEqual(os.readlink(self.project / "node_modules" / "lmfpd"), old_link)
        self.assertEqual((self.project / "package.json").read_bytes(), old_package)
        self.assertEqual((self.project / "pnpm-workspace.yaml").read_bytes(), old_workspace)
        self.assertFalse((self.project / "node_modules" / ".pnpm" / f"lmfpd@{NEW}").exists())

    def test_failed_link_rollback_retains_potentially_live_target_and_reports_paths(self) -> None:
        real_replace = fingerprint._atomic_symlink_replace
        calls = 0

        def fail_restore(link, target):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("injected rollback link failure")
            real_replace(link, target)

        with mock.patch.object(fingerprint, "_atomic_symlink_replace", side_effect=fail_restore):
            with mock.patch.object(fingerprint, "_write_atomic", side_effect=OSError("pin commit failed")):
                with self.assertRaisesRegex(UpdateError, "rollback is incomplete") as caught:
                    self.install()
        self.assertIn("injected rollback link failure", str(caught.exception))
        self.assertIn(f"lmfpd@{NEW}", os.readlink(self.project / "node_modules" / "lmfpd"))
        self.assertTrue((self.project / "node_modules" / ".pnpm" / f"lmfpd@{NEW}").is_dir())
        self.assertTrue((self.project / "node_modules" / ".pnpm" / f"lmfpd@{OLD}").is_dir())

    def test_smoke_failure_and_precommit_stop_remove_only_staged_target(self) -> None:
        old_link = os.readlink(self.project / "node_modules" / "lmfpd")

        class FailedProcess:
            def __init__(self):
                self.stdout = io.StringIO("startup failed")

            def poll(self):
                return 1

        with mock.patch.object(fingerprint, "_which_node", return_value="node"):
            with mock.patch.object(fingerprint, "_popen_factory", return_value=FailedProcess()):
                with self.assertRaisesRegex(UpdateError, "smoke test failed"):
                    install_package(self.extracted, project_dir=self.project)
        target = self.project / "node_modules" / ".pnpm" / f"lmfpd@{NEW}"
        self.assertFalse(target.exists())
        self.assertEqual(os.readlink(self.project / "node_modules" / "lmfpd"), old_link)

        stop = threading.Event()
        with mock.patch.object(fingerprint, "_run_smoke", side_effect=lambda *args: stop.set()):
            with self.assertRaisesRegex(UpdateError, "stopped"):
                install_package(self.extracted, project_dir=self.project, stopped=stop)
        self.assertFalse(target.exists())
        self.assertEqual(os.readlink(self.project / "node_modules" / "lmfpd"), old_link)

    def test_old_entry_cleanup_failure_keeps_new_bank_live_with_warning(self) -> None:
        old_entry = self.project / "node_modules" / ".pnpm" / f"lmfpd@{OLD}"
        real_rmtree = fingerprint.shutil.rmtree

        def fail_old(path, *args, **kwargs):
            if Path(path) == old_entry:
                raise OSError("injected old cleanup failure")
            return real_rmtree(path, *args, **kwargs)

        with mock.patch.object(fingerprint.shutil, "rmtree", side_effect=fail_old):
            bank, warning = self.install()
        self.assertEqual(bank.version, NEW)
        self.assertIn(str(old_entry), warning or "")
        self.assertIn("injected old cleanup failure", warning or "")
        self.assertIn(f"lmfpd@{NEW}", os.readlink(self.project / "node_modules" / "lmfpd"))
        self.assertTrue(old_entry.exists())


class UpdateSessionTests(unittest.TestCase):
    def make_session_package(self, root: Path) -> Path:
        project = root / "project"
        package = project / "node_modules" / "lmfpd"
        package_tree(package, OLD)
        return project

    def wait_terminal(self, session, events: list[UpdateProgress], done: threading.Event) -> UpdateProgress:
        self.assertTrue(done.wait(3), "update worker did not emit a terminal event")
        self.assertIsNotNone(session._thread)
        session._thread.join(1)
        self.assertTrue(events)
        return events[-1]

    def test_skip_reason_fails_with_local_bank_without_creating_client(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = self.make_session_package(Path(temporary))
            events: list[UpdateProgress] = []
            done = threading.Event()
            factories = 0

            def factory():
                nonlocal factories
                factories += 1
                raise AssertionError("skip reason must not create a client")

            session = None

            def emit(progress: UpdateProgress) -> None:
                events.append(progress)
                if progress.kind in ("available", "current", "done", "failed", "cleanup_failed"):
                    done.set()

            session = fingerprint.FingerprintBankUpdateSession(emit, project_dir=project,
                                                               client_factory=factory)
            session.check_only("detector unavailable")
            terminal = self.wait_terminal(session, events, done)
            self.assertEqual(factories, 0)
            self.assertEqual(terminal.kind, "failed")
            self.assertIn("Update unavailable", terminal.message)
            self.assertIn("detector unavailable", terminal.message)
            self.assertEqual((terminal.installed_version, terminal.built_at, terminal.models),
                             (OLD, DATE, 2))
            self.assertFalse(session.running)

    def test_injected_check_uses_keyword_contract_and_closes_before_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = self.make_session_package(Path(temporary))
            events: list[UpdateProgress] = []
            done = threading.Event()
            closed = threading.Event()
            calls = []

            class TrackingClient(httpx.Client):
                def close(self):
                    closed.set()
                    super().close()

            def factory():
                return TrackingClient(transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json={"name": "lmfpd", "version": NEW})
                ))

            def run_check(client, *, package_dir, stopped):
                calls.append((client, package_dir, stopped()))
                return UpdateCheck(OLD, NEW, True, None)

            session = None

            def emit(progress: UpdateProgress) -> None:
                events.append(progress)
                if progress.kind in ("available", "current", "failed", "done", "cleanup_failed"):
                    self.assertTrue(closed.is_set())
                    self.assertFalse(session.running)
                    done.set()

            session = fingerprint.FingerprintBankUpdateSession(
                emit, client_factory=factory, project_dir=project, run_check=run_check
            )
            session.check_only()
            terminal = self.wait_terminal(session, events, done)
            self.assertEqual([event.kind for event in events], ["checking", "available"])
            self.assertEqual(terminal.latest_version, NEW)
            self.assertEqual(calls[0][1], project / "node_modules" / "lmfpd")

    def test_running_stays_true_until_worker_and_cleanup_finish(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = self.make_session_package(Path(temporary))
            started = threading.Event()
            release = threading.Event()
            events: list[UpdateProgress] = []

            def run_check(client, *, package_dir, stopped):
                started.set()
                release.wait(2)
                return UpdateCheck(OLD, NEW, True, None)

            session = fingerprint.FingerprintBankUpdateSession(
                events.append, project_dir=project,
                client_factory=lambda: httpx.Client(), run_check=run_check,
            )
            session.check_only()
            self.assertTrue(started.wait(2))
            self.assertTrue(session.running)
            release.set()
            self.assertTrue(session._thread is not None)
            session._thread.join(2)
            self.assertFalse(session.running)
            self.assertEqual(events[-1].kind, "available")

    def test_injected_update_success_and_cleanup_warning_are_terminal(self) -> None:
        for warning, terminal_kind in ((None, "done"), ("manual cleanup", "cleanup_failed")):
            with self.subTest(terminal_kind=terminal_kind), tempfile.TemporaryDirectory() as temporary:
                project = self.make_session_package(Path(temporary))
                events: list[UpdateProgress] = []
                done = threading.Event()
                closed = threading.Event()

                class TrackingClient(httpx.Client):
                    def close(self):
                        closed.set()
                        super().close()

                def run_install(client, *, project_dir, emit, stopped):
                    self.assertEqual(Path(project_dir), project)
                    self.assertFalse(stopped())
                    emit(UpdateProgress("installing", percent=100))
                    return InstalledBank(NEW, DATE, 2), warning

                session = None

                def emit(progress: UpdateProgress) -> None:
                    events.append(progress)
                    if progress.kind in ("done", "cleanup_failed", "failed", "current"):
                        self.assertTrue(closed.is_set())
                        self.assertFalse(session.running)
                        done.set()

                session = fingerprint.FingerprintBankUpdateSession(
                    emit, client_factory=lambda: TrackingClient(), project_dir=project,
                    run_install=run_install,
                )
                session.update_now()
                terminal = self.wait_terminal(session, events, done)
                self.assertEqual(terminal.kind, terminal_kind, terminal.message)
                self.assertEqual(terminal.installed_version, NEW)
                if terminal_kind == "done":
                    self.assertEqual(terminal.message,
                        "Updated the fingerprint library to 0.0.1797262339407. Run pnpm install "
                        "in llm-model-tester/ once to refresh the lockfile; until then the app uses "
                        "the updated library directly.")
                else:
                    self.assertEqual(terminal.message, warning)
                self.assertEqual(sum(event.kind in ("done", "cleanup_failed", "failed", "current")
                                     for event in events), 1)

    def test_cleanup_failures_become_terminal_after_both_attempts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = self.make_session_package(Path(temporary))
            events: list[UpdateProgress] = []
            done = threading.Event()
            client_closed = threading.Event()
            temp_cleanup_attempted = threading.Event()
            work_dir = None
            session = None

            class FailingClient(httpx.Client):
                def close(self):
                    client_closed.set()
                    raise OSError("client cleanup broke")

            def run_install(client, *, project_dir, emit, stopped):
                nonlocal work_dir
                work_dir = session._new_temp_dir()
                return InstalledBank(NEW, DATE, 2), None

            def fail_temp_cleanup(path, *args, **kwargs):
                if Path(path) == work_dir:
                    temp_cleanup_attempted.set()
                    raise OSError("temporary cleanup broke")
                return real_rmtree(path, *args, **kwargs)

            real_rmtree = fingerprint.shutil.rmtree

            def emit(progress: UpdateProgress) -> None:
                events.append(progress)
                if progress.kind in ("done", "cleanup_failed", "failed", "current"):
                    self.assertTrue(client_closed.is_set())
                    self.assertTrue(temp_cleanup_attempted.is_set())
                    self.assertFalse(session.running)
                    done.set()

            session = fingerprint.FingerprintBankUpdateSession(
                emit, client_factory=lambda: FailingClient(), project_dir=project,
                run_install=run_install,
            )
            try:
                with mock.patch.object(fingerprint.shutil, "rmtree", side_effect=fail_temp_cleanup):
                    session.update_now()
                    terminal = self.wait_terminal(session, events, done)
                self.assertEqual(terminal.kind, "cleanup_failed")
                self.assertIn("client cleanup broke", terminal.message)
                self.assertIn("temporary cleanup broke", terminal.message)
                self.assertTrue(work_dir.is_dir())
                self.assertFalse(session.running)
            finally:
                if work_dir is not None and work_dir.exists():
                    real_rmtree(work_dir)

    def test_default_update_current_skips_download(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = self.make_session_package(Path(temporary))
            events: list[UpdateProgress] = []
            done = threading.Event()
            requests: list[str] = []
            response_payload = latest_metadata(OLD)

            def handler(request):
                requests.append(request.url.path)
                return httpx.Response(200, json=response_payload)

            session = None

            def emit(progress: UpdateProgress) -> None:
                events.append(progress)
                if progress.kind in ("current", "failed", "done", "cleanup_failed"):
                    done.set()

            session = fingerprint.FingerprintBankUpdateSession(
                emit, client_factory=lambda: mock_client(handler), project_dir=project
            )
            session.update_now()
            terminal = self.wait_terminal(session, events, done)
            self.assertEqual(terminal.kind, "current")
            self.assertEqual(requests, ["/lmfpd/latest"])
            self.assertNotIn("downloading", [event.kind for event in events])

    def test_default_update_installs_verified_archive_in_disposable_pnpm_project(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = pnpm_project(root)
            extracted = package_tree(root / "new-package", NEW, DEPS)
            archive, _decoded = package_tarball(extracted)
            payload = latest_metadata(NEW, body=archive)
            payload["dist"] = {
                **payload["dist"],
                "tarball": "https://registry.npmjs.org/lmfpd/-/lmfpd-new.tgz",
                "shasum": hashlib.sha1(archive).hexdigest(),
                "integrity": sri(archive),
                "unpackedSize": sum(path.stat().st_size for path in extracted.rglob("*") if path.is_file()),
            }
            requests: list[str] = []

            def handler(request):
                requests.append(request.url.path)
                if request.url.path == "/lmfpd/latest":
                    return httpx.Response(200, json=payload)
                if request.url.path == "/lmfpd/-/lmfpd-new.tgz":
                    return httpx.Response(200, content=archive,
                                           headers={"content-length": str(len(archive))})
                return httpx.Response(404)

            events: list[UpdateProgress] = []
            done = threading.Event()
            closed = threading.Event()

            class TrackingClient(httpx.Client):
                def close(self):
                    closed.set()
                    super().close()

            session = None

            def emit(progress: UpdateProgress) -> None:
                events.append(progress)
                if progress.kind in ("done", "cleanup_failed", "failed", "current"):
                    self.assertTrue(closed.is_set())
                    self.assertFalse(session.running)
                    done.set()

            session = fingerprint.FingerprintBankUpdateSession(
                emit, client_factory=lambda: TrackingClient(transport=httpx.MockTransport(handler)),
                project_dir=project,
            )
            with mock.patch.object(fingerprint, "_which_node", return_value=None):
                session.update_now()
                terminal = self.wait_terminal(session, events, done)
            self.assertEqual(terminal.kind, "done", terminal.message)
            self.assertEqual(requests, ["/lmfpd/latest", "/lmfpd/-/lmfpd-new.tgz"])
            self.assertIn("downloading", [event.kind for event in events])
            self.assertNotIn("available", [event.kind for event in events])
            self.assertEqual(installed_bank(project / "node_modules" / "lmfpd").version, NEW)
            self.assertEqual(
                os.readlink(project / "node_modules" / "lmfpd"),
                f".pnpm/lmfpd@{NEW}/node_modules/lmfpd",
            )


if __name__ == "__main__":
    unittest.main()
