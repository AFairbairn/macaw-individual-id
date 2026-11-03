"""
Tests for the embedding paths. bacpipe names its output directory after the
audio directory it is given, so that directory must be named after the species
and must hold every call.
"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
SPECIES = CONFIG["species"]


def load_stage_one():
    """Import 01_extract_embeddings.py, whose name is not a valid identifier."""
    path = ROOT / "src/01_extract_embeddings.py"
    spec = importlib.util.spec_from_file_location("stage_one", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_audio_tree(root, species):
    """Write one empty file for every clip of one species, at its real path."""
    master = ROOT / f"data/{species}/metadata/{species}_master.csv"
    if not master.exists():
        pytest.skip(f"{master} not found.")
    table = pd.read_csv(master, dtype=str)
    for relative in table["rel_audio_path"]:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
    return len(table)


@pytest.mark.parametrize("species", SPECIES)
def test_audio_dir_is_named_after_the_species(tmp_path, monkeypatch, species):
    """bacpipe names its output directory after the directory it is given."""
    stage_one = load_stage_one()
    build_audio_tree(tmp_path, species)
    monkeypatch.setattr(stage_one.common, "resolve_data", lambda: tmp_path / "data")

    audio_dir = stage_one.audio_dir_for(species)

    assert audio_dir.name == species, (
        f"bacpipe writes to bacpipe_results/{audio_dir.name}/, but the later "
        f"stages read bacpipe_results/{species}/."
    )


@pytest.mark.parametrize("species", SPECIES)
def test_audio_dir_holds_every_clip(tmp_path, monkeypatch, species):
    """The directory handed to bacpipe holds every clip of the species."""
    stage_one = load_stage_one()
    expected = build_audio_tree(tmp_path, species)
    monkeypatch.setattr(stage_one.common, "resolve_data", lambda: tmp_path / "data")

    audio_dir = stage_one.audio_dir_for(species)
    found = len(list(audio_dir.rglob("*.wav")))

    assert found == expected, f"{audio_dir} holds {found} clips. The master table lists {expected}."


@pytest.mark.parametrize("species", SPECIES)
def test_readers_and_writer_agree(species):
    """Stage 1 writes, and common.py reads, the same directory."""
    written = f"bacpipe_results/{species}/embeddings"
    for name in ("src/01_extract_embeddings.py", "src/common.py"):
        text = (ROOT / name).read_text()
        assert "bacpipe_results/{species}/embeddings" in text, (
            f"{name} no longer reads {written}. Check it against "
            "audio_dir_for in src/01_extract_embeddings.py."
        )
