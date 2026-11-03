"""
Tests for config.yaml.

Every key the code reads exists, every subset rule is well formed, and no key
is defined twice.
"""

import ast
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
SOURCES = sorted(ROOT.glob("src/*.py"))


def string_index(node):
    """Return the string of CONFIG["key"] or SETTINGS["key"], else None."""
    if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        return node.slice.value
    return None


def keys_read_by(path):
    """Return the config keys one script reads, as (block, key) pairs.

    CONFIG["key"] and common.CONFIG["key"] give (None, key). SETTINGS["key"]
    gives ("metric_learning", key), because SETTINGS is that block.
    """
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Subscript) and string_index(node):
            value = node.value
            name = value.id if isinstance(value, ast.Name) else getattr(value, "attr", None)
            if name == "CONFIG":
                found.add((None, string_index(node)))
            elif name == "SETTINGS":
                found.add(("metric_learning", string_index(node)))
    return found


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_every_key_the_code_reads_exists(path):
    for block, key in keys_read_by(path):
        holder = CONFIG if block is None else CONFIG[block]
        assert key in holder, f"{path.name} reads {key} from config.yaml, which has no such key."


@pytest.mark.parametrize("species", CONFIG["species"])
def test_every_subset_rule_is_one_column_and_one_value(species):
    subsets = CONFIG["subsets"][species]
    assert subsets
    for rule in subsets.values():
        assert rule is None or len(rule) == 1


def test_no_key_is_defined_twice():
    text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    top_level = re.findall(r"(?m)^([a-z_]+):", text)
    assert len(top_level) == len(set(top_level))
