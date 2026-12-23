# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Keeps tests that share an expensive setup in one parallel worker (``pytest -n auto --dist loadgroup``).

A module fixture or a ``setUpClass`` runs once in every worker that gets a test needing it. Many here simulate for a minute,
and spread over four workers they were more than half of the work. Every other test still goes to whichever worker is free."""

import unittest

import pytest


def _shared(item) -> set[str]:
    """What ``item`` shares with other tests: its class, if that has a ``setUpClass``, and its module's fixtures."""
    cls = item.cls
    if cls is not None and issubclass(cls, unittest.TestCase):
        own = cls.setUpClass.__func__ is not unittest.TestCase.setUpClass.__func__
        return {f"{item.module.__name__}::{cls.__name__}"} if own else set()
    fixtures = item._fixtureinfo.name2fixturedefs
    return {f"{item.module.__name__}::{name}" for name, found in fixtures.items() if found[-1].scope == "module"}


@pytest.hookimpl(tryfirst=True)  # before pytest-xdist reads the marks
def pytest_collection_modifyitems(items):
    group: dict[str, str] = {}

    def root(name: str) -> str:
        while group.setdefault(name, name) != name:
            name = group[name]
        return name

    shared = [sorted(_shared(item)) for item in items]
    for names in shared:  # a test that needs two setups ties their groups together
        for name in names[1:]:
            group[root(name)] = root(names[0])
    for item, names in zip(items, shared, strict=True):
        if names:
            item.add_marker(pytest.mark.xdist_group(root(names[0])))
