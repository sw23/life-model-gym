# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Privacy and bias guards for training, evaluation and data generation.

Three checks keep real households out of everything this package produces:

* :func:`require_synthetic_source` refuses a path inside a private directory (any ``my-models``
  directory, and this repo's own private directory wherever its symlinks lead). Entry points that
  train, evaluate or generate data call it on every path they are given.
* :func:`assert_seed_reproducible` runs a generator twice on one seed and requires byte-identical
  output, so a dataset is a function of its seed and the code alone.
* :func:`network_disabled` (and the :func:`offline` decorator) makes opening a network socket
  raise, so the adviser's runtime can be tested offline.

Standard library only; ``socket``, ``json`` and ``dataclasses`` are imported when first needed.
"""

from __future__ import annotations

import contextlib
import functools
import os
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PurePath
from typing import Any

from life_model_gym.paths import REPO

__all__ = [
    "PRIVATE_DIRS",
    "PRIVATE_DIR_NAME",
    "REPO_PRIVATE_DIR",
    "NetworkDisabledError",
    "NetworkGuard",
    "NotReproducibleError",
    "PrivateSourceError",
    "assert_seed_reproducible",
    "network_disabled",
    "offline",
    "require_synthetic_source",
]

#: Name of a directory holding real household files. Matched in any case, at any depth.
PRIVATE_DIR_NAME = "my-models"
#: This repo's private directory (git-ignored). Refused also where its symlinks lead.
REPO_PRIVATE_DIR = REPO / PRIVATE_DIR_NAME
#: Directories refused by default, whatever their name, together with every ``my-models`` directory.
PRIVATE_DIRS: tuple[Path, ...] = (REPO_PRIVATE_DIR,)


class PrivateSourceError(ValueError):
    """A path given to a training, evaluation or data-generation entry point is a real household's."""


class NotReproducibleError(AssertionError):
    """A generator's output depends on something besides its seed."""


class NetworkDisabledError(OSError):
    """A network socket or name lookup was attempted while the network guard was active.

    An ``OSError`` so that clients fail the way they do offline; :attr:`NetworkGuard.attempts`
    records every attempt, including those a client caught and swallowed.
    """


# --------------------------------------------------------------------------------------------
# Private paths
# --------------------------------------------------------------------------------------------


def _folded_parts(path: str) -> tuple[str, ...]:
    return tuple(part.casefold() for part in PurePath(os.path.normcase(path)).parts)


def _names_private_dir(path: str) -> bool:
    name = PRIVATE_DIR_NAME.casefold()
    return any(part == name for part in _folded_parts(path))


def _is_within(path: str, directory: str) -> bool:
    child, parent = _folded_parts(path), _folded_parts(directory)
    return len(child) >= len(parent) and child[: len(parent)] == parent


def require_synthetic_source(
    path: str | bytes | os.PathLike, *, private_dirs: Iterable[os.PathLike] | None = None
) -> Path:
    """Return ``path`` as a :class:`~pathlib.Path`, or raise :class:`PrivateSourceError` if it is private.

    A path is private when it is, or resolves through symlinks to, a location inside a directory
    named ``my-models`` (in any case, at any depth), or inside one of ``private_dirs`` (default
    :data:`PRIVATE_DIRS`, this repo's private directory) or wherever that directory's own symlinks
    lead. A path that names a ``my-models`` component anywhere is refused even when it steps back
    out with ``..``. Relative paths are judged from the working directory.

    The check is lexical plus :func:`os.path.realpath`: it never opens or reads the file, the
    path need not exist, and a path that names a private directory is refused before anything is
    looked up on disk. Hard links and copies of a private file are not detectable this way.
    """
    raw = os.fsdecode(path)
    given = Path(raw)
    absolute = os.path.abspath(raw)
    if _names_private_dir(raw) or _names_private_dir(absolute):
        raise _private(given)
    dirs = [os.fsdecode(d) for d in (PRIVATE_DIRS if private_dirs is None else private_dirs)]
    for directory in dirs:
        if _is_within(absolute, os.path.abspath(directory)):
            raise _private(given)
    resolved = os.path.realpath(raw)
    if _names_private_dir(resolved):
        raise _private(given)
    for directory in dirs:
        if _is_within(resolved, os.path.realpath(directory)):
            raise _private(given)
    return given


def _private(path: Path) -> PrivateSourceError:
    return PrivateSourceError(
        f"{path} is in a private directory: training, evaluation and data generation take generated "
        f"households only, never a file from {PRIVATE_DIR_NAME}/"
    )


# --------------------------------------------------------------------------------------------
# Seed reproducibility
# --------------------------------------------------------------------------------------------


def _jsonable(obj: Any) -> Any:
    import dataclasses

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if isinstance(obj, (set, frozenset)):
        raise TypeError("a set has no stable order; sort it or pass serialize= to assert_seed_reproducible")
    if isinstance(obj, Iterator):
        return list(obj)
    raise TypeError(f"cannot serialize {type(obj).__name__}; pass serialize= to assert_seed_reproducible")


def _default_serialize(obj: Any) -> bytes:
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj)
    if isinstance(obj, str):
        return obj.encode("utf-8")
    import json

    return json.dumps(obj, default=_jsonable, ensure_ascii=False).encode("utf-8")


def _excerpt(data: bytes, at: int, width: int = 40) -> str:
    start = max(0, at - width)
    text = data[start : at + width].decode("utf-8", errors="replace")
    return ("..." if start else "") + repr(text) + ("..." if at + width < len(data) else "")


def _difference(first: bytes, second: bytes) -> str:
    at = next((i for i, (a, b) in enumerate(zip(first, second)) if a != b), min(len(first), len(second)))
    line = first.count(b"\n", 0, at) + 1
    column = at - (first.rfind(b"\n", 0, at) + 1) + 1
    where = f"byte {at} (line {line}, column {column})"
    if at == min(len(first), len(second)):
        longer = "second" if len(second) > len(first) else "first"
        return f"outputs agree up to {where}, where the {longer} run is longer ({len(first)} vs {len(second)} bytes)"
    return f"outputs first differ at {where}: first run {_excerpt(first, at)}, second run {_excerpt(second, at)}"


def assert_seed_reproducible(
    generate: Callable[[int], Any],
    seed: int,
    *,
    serialize: Callable[[Any], bytes] | None = None,
    other_seed: int | None = None,
) -> bytes:
    """Call ``generate(seed)`` twice and require byte-identical serialized outputs; return the bytes.

    Bytes are compared as they are, text as UTF-8, anything else as JSON in its own key order
    (dataclasses as dicts, paths as POSIX strings, iterators as lists; a set or an unknown object
    needs ``serialize=``). On a mismatch :class:`NotReproducibleError` names the first differing
    byte, its line and column, and an excerpt of both runs there.

    Two identical runs show the output depends only on the seed and what stays fixed between calls
    (the code and constant inputs); with ``other_seed`` the output for that seed must also differ,
    which catches a generator that ignores its seed.
    """
    to_bytes = serialize or _default_serialize
    first = to_bytes(generate(seed))
    second = to_bytes(generate(seed))
    if first != second:
        raise NotReproducibleError(f"generate(seed={seed}) is not reproducible: {_difference(first, second)}")
    if other_seed is not None and to_bytes(generate(other_seed)) == first:
        raise NotReproducibleError(
            f"generate ignores its seed: seed={seed} and seed={other_seed} give byte-identical output"
        )
    return first


# --------------------------------------------------------------------------------------------
# Network guard
# --------------------------------------------------------------------------------------------

_LOOKUPS = ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo", "create_connection")
_SOCKET_METHODS = ("connect", "connect_ex", "sendto", "sendmsg")


class NetworkGuard:
    """The active network guard; :attr:`attempts` describes each refused attempt, in order."""

    def __init__(self) -> None:
        self.attempts: list[str] = []

    def refuse(self, what: str) -> NetworkDisabledError:
        self.attempts.append(what)
        return NetworkDisabledError(f"network access is disabled: {what}")


@contextlib.contextmanager
def network_disabled() -> Iterator[NetworkGuard]:
    """Make opening a network socket raise :class:`NetworkDisabledError` inside the block.

    Creating any socket that is not ``AF_UNIX`` raises (``socket.socket()`` defaults to TCP), as do
    ``connect``, ``connect_ex``, ``sendto`` and ``sendmsg`` on a network socket opened before the
    block, and the name lookups (``getaddrinfo``, ``gethostbyname``, ...). Local sockets
    (``socketpair``, the pipes behind process pools, the forkserver, asyncio's self-pipe) and file
    IO are untouched. Yields a :class:`NetworkGuard` recording every refused attempt.

    The patch is process-wide while active and is undone on exit, restoring exactly what was there
    before (so guards nest). It covers this process only: a worker process it starts is not
    guarded, and code calling the C-level ``_socket`` module directly is not seen.
    """
    import socket

    guard = NetworkGuard()
    cls = socket.socket
    local = {getattr(socket, "AF_UNIX", None)} - {None}
    saved_methods = [
        (name, name in cls.__dict__, getattr(cls, name))
        for name in ("__init__", *_SOCKET_METHODS)
        if hasattr(cls, name)
    ]
    saved_lookups = [(name, getattr(socket, name)) for name in _LOOKUPS if hasattr(socket, name)]
    original_init = cls.__init__

    def guarded_init(self, family=-1, type=-1, proto=-1, fileno=None):
        if fileno is None and (socket.AF_INET if family == -1 else family) not in local:
            raise guard.refuse(f"opening a socket of family {family!r}")
        original_init(self, family, type, proto, fileno)
        if self.family not in local:
            self.close()
            raise guard.refuse(f"adopting a socket of family {self.family!r}")

    def guard_method(name: str, original: Callable) -> Callable:
        @functools.wraps(original)
        def guarded(self, *args, **kwargs):
            if self.family not in local:
                raise guard.refuse(f"socket.{name} on a network socket")
            return original(self, *args, **kwargs)

        return guarded

    def guard_lookup(name: str) -> Callable:
        def guarded(*args, **kwargs):
            raise guard.refuse(f"socket.{name}")

        return guarded

    try:
        cls.__init__ = guarded_init
        for name, _, original in saved_methods[1:]:
            setattr(cls, name, guard_method(name, original))
        for name, _ in saved_lookups:
            setattr(socket, name, guard_lookup(name))
        yield guard
    finally:
        for name, was_own, original in saved_methods:
            if was_own:
                setattr(cls, name, original)
            else:
                with contextlib.suppress(AttributeError):
                    delattr(cls, name)
        for name, original in saved_lookups:
            setattr(socket, name, original)


def offline(func: Callable) -> Callable:
    """Decorate a test (or any function) to run under :func:`network_disabled`.

    In a ``unittest.TestCase``, ``self.enterContext(network_disabled())`` guards one test the same way.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with network_disabled():
            return func(*args, **kwargs)

    return wrapper
