# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The privacy and reproducibility guards: private-path refusal, seed reproducibility and the network guard.

Every path these tests touch is a fixture made in a temporary directory; the repo's own private
directory is only named, never created, listed or read.
"""

import asyncio
import concurrent.futures
import dataclasses
import multiprocessing
import os
import socket
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from life_model_gym import guards
from life_model_gym.guards import (
    NetworkDisabledError,
    NotReproducibleError,
    PrivateSourceError,
    assert_seed_reproducible,
    network_disabled,
    offline,
    require_synthetic_source,
)
from life_model_gym.paths import REPO

_SYMLINKS = hasattr(os, "symlink")


def _can_symlink(tmp: Path) -> bool:
    try:
        os.symlink(tmp, tmp / "_probe")
    except (OSError, NotImplementedError):
        return False
    os.unlink(tmp / "_probe")
    return True


class _TmpTree(unittest.TestCase):
    """A temporary tree with a private directory, an ordinary one and a custom private one."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(os.path.realpath(self._tmp.name))
        (self.root / "my-models").mkdir()
        (self.root / "my-models" / "h.yaml").write_text("synthetic: 1\n")
        (self.root / "data").mkdir()
        (self.root / "data" / "gen.yaml").write_text("synthetic: 1\n")
        (self.root / "vault").mkdir()
        (self.root / "vault" / "h.yaml").write_text("synthetic: 1\n")
        self.private_dirs = (self.root / "vault",)

    def assertRefused(self, path, **kwargs):
        kwargs.setdefault("private_dirs", self.private_dirs)
        with self.assertRaises(PrivateSourceError):
            require_synthetic_source(path, **kwargs)

    def assertAllowed(self, path, **kwargs):
        kwargs.setdefault("private_dirs", self.private_dirs)
        self.assertEqual(require_synthetic_source(path, **kwargs), Path(os.fsdecode(path)))

    def need_symlinks(self):
        if not (_SYMLINKS and _can_symlink(self.root)):
            self.skipTest("symlinks are not available here")


class RequireSyntheticSourceTest(_TmpTree):
    def test_ordinary_paths_are_allowed_and_returned(self):
        self.assertAllowed(self.root / "data" / "gen.yaml")
        self.assertAllowed(str(self.root / "data" / "gen.yaml"))
        self.assertAllowed(self.root / "data" / "not-written-yet.jsonl")
        self.assertAllowed(self.root / "data")

    def test_a_my_models_directory_at_any_depth_is_refused(self):
        self.assertRefused(self.root / "my-models" / "h.yaml")
        self.assertRefused(self.root / "my-models")
        self.assertRefused(self.root / "a" / "b" / "my-models" / "c" / "d.json")
        self.assertRefused(Path("my-models") / "h.yaml")

    def test_the_directory_name_is_matched_in_any_case(self):
        self.assertRefused(self.root / "My-Models" / "h.yaml")
        self.assertRefused(self.root / "MY-MODELS" / "h.yaml")

    def test_similar_names_are_not_private(self):
        self.assertAllowed(self.root / "my-models-synthetic" / "h.yaml")
        self.assertAllowed(self.root / "models" / "my-models.md")

    def test_a_path_that_steps_through_the_private_directory_is_refused(self):
        self.assertRefused(self.root / "my-models" / ".." / "data" / "gen.yaml")

    def test_relative_paths_are_judged_from_the_working_directory(self):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.root / "my-models")
        self.assertRefused("h.yaml")
        self.assertRefused(Path(".") / "h.yaml")
        self.assertAllowed(Path("..") / "data" / "gen.yaml")
        os.chdir(self.root / "data")
        self.assertAllowed("gen.yaml")
        self.assertRefused(Path("..") / "my-models" / "h.yaml")
        self.assertRefused(Path("..") / "vault" / "h.yaml")

    def test_a_symlink_into_a_my_models_directory_is_refused(self):
        self.need_symlinks()
        os.symlink(self.root / "my-models", self.root / "data" / "inputs")
        os.symlink(self.root / "my-models" / "h.yaml", self.root / "data" / "household.yaml")
        self.assertRefused(self.root / "data" / "inputs" / "h.yaml")
        self.assertRefused(self.root / "data" / "inputs")
        self.assertRefused(self.root / "data" / "household.yaml")

    def test_a_relative_symlink_is_resolved(self):
        self.need_symlinks()
        os.symlink(Path("..") / "my-models" / "h.yaml", self.root / "data" / "rel.yaml")
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.root / "data")
        self.assertRefused("rel.yaml")

    def test_a_dangling_symlink_into_a_private_directory_is_refused(self):
        self.need_symlinks()
        os.symlink(self.root / "my-models" / "later.yaml", self.root / "data" / "later.yaml")
        self.assertRefused(self.root / "data" / "later.yaml")

    def test_symlinks_to_ordinary_files_are_allowed(self):
        self.need_symlinks()
        os.symlink(self.root / "data" / "gen.yaml", self.root / "data" / "alias.yaml")
        self.assertAllowed(self.root / "data" / "alias.yaml")

    def test_a_named_private_directory_is_refused_whatever_it_is_called(self):
        self.assertRefused(self.root / "vault" / "h.yaml")
        self.assertRefused(self.root / "vault")
        self.assertAllowed(self.root / "vaulted" / "h.yaml")

    def test_a_named_private_directory_reached_through_a_symlink_is_refused(self):
        self.need_symlinks()
        os.symlink(self.root / "vault", self.root / "data" / "shortcut")
        self.assertRefused(self.root / "data" / "shortcut" / "h.yaml")

    def test_a_private_directory_that_is_itself_a_symlink_covers_its_target(self):
        self.need_symlinks()
        (self.root / "elsewhere").mkdir()
        (self.root / "elsewhere" / "h.yaml").write_text("synthetic: 1\n")
        repo = self.root / "repo"
        repo.mkdir()
        os.symlink(self.root / "elsewhere", repo / "private")
        self.assertRefused(self.root / "elsewhere" / "h.yaml", private_dirs=(repo / "private",))
        self.assertRefused(repo / "private" / "h.yaml", private_dirs=(repo / "private",))

    def test_the_repo_private_directory_is_refused_by_default(self):
        self.assertEqual(guards.REPO_PRIVATE_DIR, REPO / "my-models")
        with self.assertRaises(PrivateSourceError):
            require_synthetic_source(guards.REPO_PRIVATE_DIR / "h.yaml")
        self.assertIn(guards.REPO_PRIVATE_DIR, guards.PRIVATE_DIRS)

    def test_the_file_is_never_opened(self):
        path = self.root / "data" / "unreadable.yaml"
        path.write_text("synthetic: 1\n")
        os.chmod(path, 0)
        self.addCleanup(os.chmod, path, 0o600)
        self.assertAllowed(path)

    def test_bytes_and_path_like_inputs_are_accepted(self):
        self.assertRefused(os.fsencode(self.root / "my-models" / "h.yaml"))
        self.assertAllowed(os.fsencode(self.root / "data" / "gen.yaml"))

    def test_the_error_is_a_value_error_naming_the_path(self):
        with self.assertRaises(ValueError) as ctx:
            require_synthetic_source(self.root / "my-models" / "h.yaml", private_dirs=())
        self.assertIn("h.yaml", str(ctx.exception))
        self.assertIn("generated", str(ctx.exception))


@dataclasses.dataclass(frozen=True)
class _Record:
    seed: int
    values: tuple


def _deterministic(seed):
    import random

    rng = random.Random(seed)
    return [_Record(seed, tuple(rng.randint(0, 9) for _ in range(5))) for _ in range(3)]


class SeedReproducibleTest(unittest.TestCase):
    def test_a_deterministic_generator_passes_and_returns_its_bytes(self):
        out = assert_seed_reproducible(_deterministic, 7)
        self.assertIsInstance(out, bytes)
        self.assertIn(b'"seed": 7', out)

    def test_bytes_and_text_outputs_are_compared_as_they_are(self):
        self.assertEqual(assert_seed_reproducible(lambda s: f"line {s}\n", 3), b"line 3\n")
        self.assertEqual(assert_seed_reproducible(lambda s: bytes([s]), 3), b"\x03")

    def test_iterators_are_materialized(self):
        out = assert_seed_reproducible(lambda s: (i * s for i in range(3)), 2)
        self.assertEqual(out, b"[0, 2, 4]")

    def test_a_custom_serializer_is_used(self):
        out = assert_seed_reproducible(lambda s: {"s": s}, 5, serialize=lambda obj: repr(obj).encode())
        self.assertEqual(out, b"{'s': 5}")

    def test_hidden_state_is_caught_with_the_difference_located(self):
        calls = []

        def leaky(seed):
            calls.append(seed)
            lines = [f"row {i}: seed {seed}" for i in range(4)]
            lines[2] = f"row 2: call {len(calls)}"
            return "\n".join(lines)

        with self.assertRaises(NotReproducibleError) as ctx:
            assert_seed_reproducible(leaky, 11)
        message = str(ctx.exception)
        self.assertIn("seed=11", message)
        self.assertIn("line 3", message)
        self.assertIn("call 1", message)
        self.assertIn("call 2", message)
        self.assertIsInstance(ctx.exception, AssertionError)

    def test_outputs_of_different_lengths_are_reported(self):
        state = {"n": 0}

        def growing(seed):
            state["n"] += 1
            return "x" * (3 + state["n"])

        with self.assertRaises(NotReproducibleError) as ctx:
            assert_seed_reproducible(growing, 1)
        self.assertIn("longer", str(ctx.exception))

    def test_dict_order_counts(self):
        state = {"n": 0}

        def reordered(seed):
            state["n"] += 1
            return {"a": 1, "b": 2} if state["n"] == 1 else {"b": 2, "a": 1}

        with self.assertRaises(NotReproducibleError):
            assert_seed_reproducible(reordered, 1)

    def test_a_generator_that_ignores_its_seed_fails_when_another_seed_is_given(self):
        assert_seed_reproducible(_deterministic, 7, other_seed=8)
        with self.assertRaises(NotReproducibleError) as ctx:
            assert_seed_reproducible(lambda s: "constant", 7, other_seed=8)
        self.assertIn("ignores", str(ctx.exception))

    def test_unordered_and_unknown_objects_need_a_serializer(self):
        with self.assertRaises(TypeError):
            assert_seed_reproducible(lambda s: {s, s + 1}, 1)
        with self.assertRaises(TypeError):
            assert_seed_reproducible(lambda s: object(), 1)


def _tcp_socket():
    return socket.socket(socket.AF_INET, socket.SOCK_STREAM)


def _patched_state():
    cls = socket.socket
    names = ("__init__", "connect", "connect_ex", "sendto", "sendmsg")
    return (
        tuple((name, name in cls.__dict__, getattr(cls, name, None)) for name in names),
        tuple(getattr(socket, name) for name in ("getaddrinfo", "gethostbyname", "create_connection")),
    )


class NetworkDisabledTest(unittest.TestCase):
    def test_opening_a_network_socket_raises(self):
        with network_disabled() as guard:
            with self.assertRaises(NetworkDisabledError):
                _tcp_socket()
            with self.assertRaises(NetworkDisabledError):
                socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
            with self.assertRaises(NetworkDisabledError):
                socket.socket()
        self.assertEqual(len(guard.attempts), 3)

    def test_name_lookups_and_connections_raise(self):
        with network_disabled() as guard:
            with self.assertRaises(NetworkDisabledError):
                socket.getaddrinfo("localhost", 80)
            with self.assertRaises(NetworkDisabledError):
                socket.gethostbyname("localhost")
            with self.assertRaises(NetworkDisabledError):
                socket.create_connection(("127.0.0.1", 9), timeout=1)
        self.assertGreaterEqual(len(guard.attempts), 3)

    def test_the_error_is_an_os_error_so_clients_fail_as_offline(self):
        self.assertTrue(issubclass(NetworkDisabledError, OSError))
        with network_disabled() as guard, self.assertRaises(urllib.error.URLError):
            urllib.request.urlopen("http://127.0.0.1:9/", timeout=1)
        self.assertTrue(guard.attempts, "a swallowed attempt is still recorded")

    def test_a_socket_opened_before_the_guard_cannot_connect_inside_it(self):
        sock = _tcp_socket()
        self.addCleanup(sock.close)
        with network_disabled():
            with self.assertRaises(NetworkDisabledError):
                sock.connect(("127.0.0.1", 9))
            with self.assertRaises(NetworkDisabledError):
                sock.connect_ex(("127.0.0.1", 9))

    def test_the_previous_state_is_restored_on_exit_even_after_an_error(self):
        before = _patched_state()
        with self.assertRaises(RuntimeError), network_disabled():
            self.assertNotEqual(_patched_state(), before)
            raise RuntimeError("boom")
        self.assertEqual(_patched_state(), before)
        sock = _tcp_socket()
        sock.close()

    def test_nested_guards_restore_in_order(self):
        before = _patched_state()
        with network_disabled():
            inner_before = _patched_state()
            with network_disabled():
                pass
            self.assertEqual(_patched_state(), inner_before)
            with self.assertRaises(NetworkDisabledError):
                _tcp_socket()
        self.assertEqual(_patched_state(), before)

    @unittest.skipUnless(hasattr(socket, "AF_UNIX"), "local sockets need AF_UNIX")
    def test_local_sockets_file_io_and_event_loops_still_work(self):
        with network_disabled() as guard:
            left, right = socket.socketpair()
            with left, right:
                left.sendall(b"ping")
                self.assertEqual(right.recv(4), b"ping")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "out.txt"
                path.write_text("written offline\n")
                self.assertEqual(path.read_text(), "written offline\n")
            self.assertEqual(asyncio.run(asyncio.sleep(0, result=5)), 5)
        self.assertEqual(guard.attempts, [])

    def test_process_pools_still_work(self):
        for method in multiprocessing.get_all_start_methods():
            with self.subTest(start_method=method):
                with network_disabled() as guard:
                    ctx = multiprocessing.get_context(method)
                    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
                        self.assertEqual(list(pool.map(abs, [-1, -2, -3])), [1, 2, 3])
                        self.assertNotEqual(pool.submit(os.getpid).result(), os.getpid())
                self.assertEqual(guard.attempts, [])

    def test_offline_decorates_a_test_function(self):
        @offline
        def probe(value):
            with self.assertRaises(NetworkDisabledError):
                _tcp_socket()
            return value * 2

        before = _patched_state()
        self.assertEqual(probe(4), 8)
        self.assertEqual(probe.__name__, "probe")
        self.assertEqual(_patched_state(), before)

    def test_unittest_cases_can_enter_the_guard_for_one_test(self):
        guard = self.enterContext(network_disabled())
        with self.assertRaises(NetworkDisabledError):
            _tcp_socket()
        self.assertEqual(len(guard.attempts), 1)


class ImportLightTest(unittest.TestCase):
    def test_the_module_uses_only_the_standard_library(self):
        import ast
        import sys

        tree = ast.parse(Path(guards.__file__).read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported.add(node.module.split(".")[0])
        self.assertLessEqual(imported, {*sys.stdlib_module_names, "life_model_gym"})
        self.assertEqual(
            [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and "life_model_gym" in n.module],
            ["life_model_gym.paths"],
        )


if __name__ == "__main__":
    unittest.main()
