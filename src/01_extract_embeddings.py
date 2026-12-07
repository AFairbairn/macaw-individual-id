#!/usr/bin/env python
"""
01_extract_embeddings.py

PURPOSE
    Compute the embedding of every call with the 15 pre-trained models: 13
    through bacpipe, and ECAPA-TDNN and WavLM through SpeechBrain and Hugging
    Face Transformers. Stop at the first model that does not give a usable
    embedding for every call.

USAGE
    python src/01_extract_embeddings.py --species aa --device cuda
    python src/01_extract_embeddings.py --species ag --device cuda --clear

    To recompute one model, or a few, without touching the rest:
    python src/01_extract_embeddings.py --species ag --models beats,audiomae

INPUT
    The published audio of one species, under the dataset root.

OUTPUT
    bacpipe_results/<species>/embeddings/<stamp>___<model>-<species>/.../
        One .npy file for each call and each model.
    logs/extraction/<species>_<model>.log
        Everything the model and its libraries print.

WHEN A MODEL FAILS
    A model fails when bacpipe skips a call or raises an error, when a call has
    no file, or when a file does not load or holds a value that is not finite.
    The script then stops and keeps every model before it. To compute the
    failed model again, run the script with --models <name>.

THE DEVICE
    The torch models run on the device given by --device. The TensorFlow
    models (birdnet, perch_bird, surfperch) run on CPU, because torch installs
    a cuDNN that this TensorFlow cannot use. avesecho_passt runs on CPU, because
    on CUDA it fails on every call (cpu_only_models in config.yaml).
"""

import argparse
import contextlib
import hashlib
import logging
import os
import re
import shutil
import sys
import tarfile
import time
import traceback
import zipfile
from pathlib import Path

# BirdNET ships a Keras 3 checkpoint. Set this before TensorFlow is imported.
os.environ["TF_USE_LEGACY_KERAS"] = "0"

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import common  # noqa: E402

ROOT = common.ROOT
CONFIG = common.CONFIG

# The 13 models that bacpipe provides.
BACPIPE_MODELS = [
    "birdnet",
    "perch_bird",
    "perch_v2",
    "surfperch",
    "convnext_birdset",
    "audioprotopnet",
    "avesecho_passt",
    "birdmae",
    "birdaves_especies",
    "aves_especies",
    "beats",
    "biolingual",
    "audiomae",
]

# The 2 speech models. These come from speechbrain and transformers.
SPEECH_MODELS = ["ecapa_tdnn", "wavlm_base_plus_sv"]

CPU_ONLY_MODELS = set(CONFIG["cpu_only_models"])

# The working sample rate of the speech models.
SPEECH_SAMPLE_RATE = 16000


def audio_dir_for(species):
    """Return the audio directory of one species.

    bacpipe names its output directory after the audio directory, so the
    embeddings go to bacpipe_results/<species>/.
    """
    root = common.resolve_data() / species
    if root.is_dir() and any(root.rglob("*.wav")):
        return root
    raise SystemExit(f"No audio found for {species} under {root}.")


# The settings this pipeline writes into the settings.yaml of the installed
# bacpipe package, before bacpipe is first imported. The species classifier
# fails on a call shorter than one model window, and bacpipe then skips the
# call. The pipeline uses only the embeddings, so the classifier is off.
# bacpipe fills each model window with silence after the call ('constant'
# pads with zeros), as the speech models and the MFCC do.
BACPIPE_SETTINGS = {
    "run_pretrained_classifier": "False",
    "save_raven_tables": "False",
    "padding": "'constant'",
}


def bacpipe_settings_path():
    """Return the settings.yaml of the installed bacpipe package, without importing it."""
    import importlib.util

    spec = importlib.util.find_spec("bacpipe")
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).parent / "settings.yaml"


def hide_gpu_from_tensorflow():
    """Hide the GPU from TensorFlow, so the TensorFlow models run on CPU.

    torch installs a cuDNN that TensorFlow cannot use, and only one cuDNN loads.
    """
    try:
        import tensorflow as tf
    except ImportError:
        return
    tf.config.set_visible_devices([], "GPU")


def set_bacpipe_device(device):
    """Write the device and BACPIPE_SETTINGS into the settings.yaml of bacpipe."""
    path = bacpipe_settings_path()
    if path is None or not path.is_file():
        return

    text = path.read_text()
    updated = re.sub(r"(?m)^device:.*$", f"device: '{device}'", text)
    for key, value in BACPIPE_SETTINGS.items():
        updated = re.sub(rf"(?m)^{key}:.*$", f"{key}: {value}", updated)
    if updated != text:
        path.write_text(updated)


def clear_model_output(audio_dir, model):
    """Delete the earlier output of one model.

    bacpipe fails when it continues a partly filled output directory, so a
    model starts from an empty directory.
    """
    parent = ROOT / "bacpipe_results" / audio_dir.name / "embeddings"
    if not parent.is_dir():
        return

    for directory in sorted(parent.iterdir()):
        if not directory.is_dir() or "___" not in directory.name:
            continue
        if directory.name.split("___")[1].rsplit("-", 1)[0] != model:
            continue
        shutil.rmtree(directory)
        print(f"  removed the previous output: {directory.name}", flush=True)


class SkippedCalls(logging.Handler):
    """Count the calls that bacpipe skips, and keep the first error message."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.count = 0
        self.first = None

    def emit(self, record):
        message = record.getMessage()
        if "skipping file" not in message:
            return
        self.count += 1
        if self.first is None:
            self.first = message.strip().splitlines()[-1]


@contextlib.contextmanager
def output_to(log_path):
    """Send everything printed inside the block, also by compiled libraries, to log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    with open(log_path, "a") as handle:
        os.dup2(handle.fileno(), 1)
        os.dup2(handle.fileno(), 2)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)
            os.close(saved_out)
            os.close(saved_err)


def log_path_for(species, model):
    """Return the log file of one model."""
    return ROOT / "logs" / "extraction" / f"{species}_{model}.log"


def model_directory(species, model):
    """Return the output directory of one model, or None when there is none."""
    parent = ROOT / "bacpipe_results" / species / "embeddings"
    if not parent.is_dir():
        return None
    for directory in sorted(parent.iterdir()):
        if directory.is_dir() and "___" in directory.name:
            if directory.name.split("___")[1].rsplit("-", 1)[0] == model:
                return directory
    return None


def check_model(species, model, skipped, error, started):
    """Print one line for one model. Return True when every call is usable."""
    expected = expected_stems(species)
    directory = model_directory(species, model)
    found = found_stems(directory, model) if directory else set()
    broken = broken_stems(directory, model) if directory else set()
    missing = expected - found

    problems = []
    if error:
        problems.append(error)
    if skipped.count:
        problems.append(f"{skipped.count} calls skipped. First error: {skipped.first}")
    if missing:
        problems.append(f"{len(missing)} of {len(expected)} calls have no file")
    if broken:
        problems.append(f"{len(broken)} files hold no usable values")

    minutes, seconds = divmod(int(time.time() - started), 60)
    if problems:
        print(f"  {model:22} FAILED", flush=True)
        for problem in problems:
            print(f"  {'':22} {problem}", flush=True)
        print(f"  {'':22} Log: {log_path_for(species, model)}", flush=True)
        return False

    print(f"  {model:22} OK     {len(found)} calls  {minutes}m {seconds:02d}s", flush=True)
    return True


def is_evaluation_error(error, model):
    """Return True for the error of the bacpipe step after the embeddings.

    After it writes the embeddings, bacpipe.play looks for the species
    predictions. The classifier is off, so it raises FileNotFoundError.
    check_model then tests the embeddings.
    """
    text = str(error)
    return (
        isinstance(error, FileNotFoundError)
        and "evaluations" in text
        and model in text
        and "predictions" in text
    )


def run_bacpipe_models(audio_dir, device, wanted=None, clear=False):
    """Compute the embeddings of the bacpipe models.

    Return False at the first model that fails, and True when every model
    passes. When wanted is set, only those models run.
    """
    species = audio_dir.name
    logger = logging.getLogger("bacpipe")

    for model in [m for m in BACPIPE_MODELS if wanted is None or m in wanted]:
        model_device = "cpu" if model in CPU_ONLY_MODELS else device
        print(f"  {model:22} running on {model_device}", flush=True)
        started = time.time()
        skipped = SkippedCalls()
        error = None

        with output_to(log_path_for(species, model)):
            if clear:
                clear_model_output(audio_dir, model)
            set_bacpipe_device(model_device)
            import bacpipe

            # Every setting must have the value this pipeline wrote. If the
            # classifier is still on, bacpipe skips every call.
            for key, value in BACPIPE_SETTINGS.items():
                wanted = value.strip("'")
                found = str(getattr(bacpipe.settings, key, wanted))
                if found != wanted:
                    error = (
                        f"bacpipe.settings.{key} is {found}, not {wanted}. "
                        "Run this stage again."
                    )

            bacpipe.config.audio_dir = str(audio_dir)
            bacpipe.config.models = [model]
            bacpipe.config.dim_reduction_model = "None"
            bacpipe.config.device = model_device
            bacpipe.config.run_pretrained_classifier = False
            bacpipe.config.save_raven_tables = False
            for attribute, value in (("dashboard", False), ("evaluation_task", None)):
                setattr(bacpipe.config, attribute, value)

            if error is None:
                logger.addHandler(skipped)
                try:
                    bacpipe.play()
                except Exception as raised:
                    if not is_evaluation_error(raised, model):
                        error = f"bacpipe raised {type(raised).__name__}: {raised}"
                    traceback.print_exc()
                finally:
                    logger.removeHandler(skipped)

        if not check_model(species, model, skipped, error, started):
            return False
    return True


def load_audio_16k(path, device):
    """Load one call as mono at 16 kHz, padded with silence to at least 1 s.

    WavLM fails on calls that are too short. The same input is given to
    ECAPA-TDNN.
    """
    import torch
    import torchaudio

    waveform, sample_rate = torchaudio.load(str(path))

    if waveform.shape[0] > 1:
        waveform = waveform.mean(0, keepdim=True)

    if sample_rate != SPEECH_SAMPLE_RATE:
        waveform = torchaudio.transforms.Resample(sample_rate, SPEECH_SAMPLE_RATE)(waveform)

    if waveform.shape[-1] < SPEECH_SAMPLE_RATE:
        pad = SPEECH_SAMPLE_RATE - waveform.shape[-1]
        waveform = torch.nn.functional.pad(waveform, (0, pad))

    return waveform.to(device)


def build_speech_encoder(model, device):
    """Return a function that turns one waveform into one embedding vector."""
    if model == "ecapa_tdnn":
        from speechbrain.inference.speaker import EncoderClassifier

        network = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=".cache/spkrec-ecapa-voxceleb",
            run_opts={"device": device},
        )
        network.eval()
        return lambda w: network.encode_batch(w).squeeze().detach().cpu().numpy()

    from transformers import AutoFeatureExtractor, WavLMForXVector

    extractor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    network = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device)
    network.eval()

    def encode(waveform):
        inputs = extractor(
            waveform.squeeze().cpu().numpy(),
            sampling_rate=SPEECH_SAMPLE_RATE,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        return network(**inputs).embeddings.squeeze().detach().cpu().numpy()

    return encode


def run_speech_models(audio_dir, device, wanted=None, clear=False):
    """Compute the embeddings of the 2 speech models, in the bacpipe layout.

    Return False at the first model that fails.
    """
    species = audio_dir.name
    files = sorted(audio_dir.rglob("*.wav"))

    for model in [m for m in SPEECH_MODELS if wanted is None or m in wanted]:
        print(f"  {model:22} running on {device}", flush=True)
        started = time.time()
        skipped = SkippedCalls()
        error = None
        out_dir = ROOT / "bacpipe_results" / species / "embeddings" / f"speech___{model}-{species}"

        with output_to(log_path_for(species, model)):
            if clear:
                clear_model_output(audio_dir, model)
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                encode = build_speech_encoder(model, device)
            except Exception as raised:
                error = f"the model did not load. {type(raised).__name__}: {raised}"
                encode = None

            for path in files if encode else []:
                try:
                    vector = np.asarray(encode(load_audio_16k(path, device))).reshape(-1)
                    destination = (
                        out_dir / path.relative_to(audio_dir).parent / f"{path.stem}_{model}.npy"
                    )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    np.save(destination, vector)
                except Exception as raised:
                    print(f"{path.name}: {type(raised).__name__}: {raised}", flush=True)
                    skipped.count += 1
                    if skipped.first is None:
                        skipped.first = f"{type(raised).__name__}: {raised}"

        if not check_model(species, model, skipped, error, started):
            return False
    return True


# =============================================================================
# The checkpoint check, before extraction
#
# bacpipe downloads a checkpoint only when the directory of the model is empty.
# A download that stops part of the way leaves a short file, which bacpipe
# then loads on every run. This check opens every checkpoint first and stops
# the run if one does not open. --repair-checkpoints deletes the broken copies,
# so that bacpipe downloads them again.
# =============================================================================

# The default in the bacpipe settings file, used when that file cannot be read.
DEFAULT_CHECKPOINT_BASE = "bacpipe_model_checkpoints"

# The two speech models come from their own libraries and cache elsewhere, and
# the MFCC variants have no checkpoint at all.
NOT_FROM_BACPIPE = set(SPEECH_MODELS) | {"mfcc_lakdari", "mfcc_full", "mfcc_cmvn"}


def panel_models():
    """Return the models in config.yaml whose checkpoint bacpipe downloads."""
    return [name for name in CONFIG["models"] if name not in NOT_FROM_BACPIPE]


def checkpoint_root():
    """Return the directory bacpipe reads its checkpoints from (model_base_path)."""
    try:
        import bacpipe
    except ImportError:
        return ROOT / DEFAULT_CHECKPOINT_BASE

    settings = Path(bacpipe.__file__).parent / "settings.yaml"
    base = DEFAULT_CHECKPOINT_BASE
    if settings.is_file():
        loaded = yaml.safe_load(settings.read_text()) or {}
        base = loaded.get("model_base_path", DEFAULT_CHECKPOINT_BASE)

    path = Path(base)
    return path if path.is_absolute() else ROOT / path


def sha256_of(path):
    """Return the sha256 checksum of one file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def open_problem(path):
    """Open one file with the reader its format needs.

    Return an empty string when the file opens, the word 'unchecked' when this
    does not know the format, or a message when the file will not open.
    """
    suffix = path.suffix.lower()

    if suffix in (".pt", ".pth", ".ckpt"):
        try:
            import torch
        except ImportError:
            return "unchecked"
        try:
            torch.load(path, map_location="cpu", weights_only=False)
        except Exception as error:
            return f"{type(error).__name__}: {error}"
        return ""

    if suffix in (".keras", ".zip"):
        return "" if zipfile.is_zipfile(path) else "not a valid zip archive"

    if suffix in (".xz", ".gz", ".bz2", ".tar"):
        try:
            with tarfile.open(path) as archive:
                archive.getmembers()
        except Exception as error:
            return f"{type(error).__name__}: {error}"
        return ""

    return "unchecked"


def recorded_checksums():
    """Return the sha256 recorded in config.yaml, keyed by relative path."""
    recorded = {}
    for entry in (CONFIG.get("checkpoints") or {}).values():
        recorded.update(entry.get("sha256") or {})
    return recorded


def check_one_checkpoint(root, model, checksums):
    """Check one model. Return (state, [messages]).

    The state is 'ok', 'absent', 'broken' or 'unchecked'.
    """
    directory = root / model
    if not directory.is_dir():
        return "absent", ["no directory. bacpipe downloads it when this stage runs."]

    files = [p for p in sorted(directory.rglob("*")) if p.is_file() and ".cache" not in p.parts]
    if not files:
        return "absent", ["the directory is empty."]

    messages, warnings, opened, unchecked = [], [], 0, 0
    for path in files:
        relative = path.relative_to(root).as_posix()

        expected = checksums.get(relative)
        if expected and sha256_of(path) != expected:
            messages.append(f"{relative}: the checksum does not match config.yaml.")
            continue

        problem = open_problem(path)
        if problem == "unchecked":
            unchecked += 1
        elif problem:
            warnings.append(f"{relative}: {problem} ({path.stat().st_size} bytes)")
        else:
            opened += 1

    # A recorded checksum that does not match is always fatal.
    if messages:
        return "broken", messages

    # A file that will not open stops the run only when no file of the model
    # opens. Some downloads hold files that bacpipe never reads. For example,
    # birdaves_especies also holds bioxn-large.pt and a .tar.xz archive.
    if opened == 0:
        if warnings:
            return "broken", warnings
        return "unchecked", [f"{unchecked} file(s), none of a format this reads."]

    summary = f"{opened} file(s) opened" + (f", {unchecked} unchecked" if unchecked else "")
    if warnings:
        return "ok", [summary + f", {len(warnings)} unused file(s) will not open"] + warnings
    return "ok", [summary]


def check_checkpoints(repair=False):
    """Check every checkpoint. Return True when the run may continue."""
    root = checkpoint_root()
    print(f"Checkpoint directory: {root}")
    if not root.is_dir():
        print("  No checkpoint has been downloaded yet.")
        print("  bacpipe downloads what it needs when it runs.")
        return True

    checksums = recorded_checksums()
    results = {model: check_one_checkpoint(root, model, checksums) for model in panel_models()}

    for model, (state, messages) in results.items():
        label = {
            "ok": "ok       ",
            "absent": "absent   ",
            "broken": "BROKEN   ",
            "unchecked": "unchecked",
        }[state]
        print(f"  {label} {model:<20} {messages[0]}")
        for line in messages[1:]:
            print(f"           {' ' * 20} {line}")

    broken = [m for m, (state, _) in results.items() if state == "broken"]
    if not broken:
        print(f"  {len(results)} model(s) checked. Every checkpoint present opens.")
        return True

    print()
    print(f"{len(broken)} checkpoint(s) will not open: {', '.join(broken)}")
    print()

    if not repair:
        print("This stage would fail on those models and write no embedding for them.")
        print("Nothing has been deleted. Choose one:")
        print()
        print("  1. Free the disk space or restore the network, then delete the")
        print("     broken copies so bacpipe fetches them again:")
        print("       python src/01_extract_embeddings.py --species aa --repair-checkpoints")
        print()
        print("  2. Copy a working checkpoint into the directory by hand.")
        print()
        print("Check the free disk space before you repair.")
        return False

    for model in broken:
        target = root / model
        print(f"  removing {target}")
        shutil.rmtree(target, ignore_errors=True)

    print()
    print(f"{len(broken)} model directory removed. bacpipe downloads them when")
    print("this stage runs. Run the pipeline again.")
    return False


# =============================================================================
# The count check, after extraction
#
# bacpipe prints tracebacks from a step this pipeline does not use, after the
# embeddings are written, and a model can write no file without an error.
# So the check loads every file.
# =============================================================================

EXPECTED_MODEL_COUNT = 15


def expected_stems(species):
    """Return the clip stems that the master table lists for one species."""
    return set(common.read_master(species)["original_stem"])


def found_stems(directory, model):
    """Return the clip stems that one model wrote."""
    suffix = f"_{model}.npy"
    return {path.name[: -len(suffix)] for path in directory.rglob(f"*{suffix}")}


def broken_stems(directory, model):
    """Return the clip stems whose file does not load, is empty, or holds a non-finite value."""
    suffix = f"_{model}.npy"
    broken = set()
    for path in directory.rglob(f"*{suffix}"):
        try:
            values = np.load(path)
            usable = values.size > 0 and bool(np.isfinite(values).all())
        except Exception:
            usable = False
        if not usable:
            broken.add(path.name[: -len(suffix)])
    return broken


def check_species_counts(species):
    """Report every model of one species. Return True when all are complete."""
    root = ROOT / f"bacpipe_results/{species}/embeddings"
    print(f"\n=== {species} ===")

    if not root.exists():
        print(f"  {root} not found.")
        return False

    expected = expected_stems(species)
    print(f"  The master table lists {len(expected)} clips.")

    directories = sorted(d for d in root.iterdir() if d.is_dir() and "___" in d.name)
    if not directories:
        print("  No model directory found.")
        return False

    all_complete = True
    for directory in directories:
        model = directory.name.split("___")[1].rsplit("-", 1)[0]
        found = found_stems(directory, model)
        missing = expected - found
        broken = broken_stems(directory, model)

        if not found:
            print(f"  {model:22} FAILED. The model wrote no file.")
            all_complete = False
        elif missing:
            print(f"  {model:22} INCOMPLETE. {len(found)}/{len(expected)} clips.")
            for stem in sorted(missing)[:3]:
                print(f"  {'':22}   missing: {stem}")
            if len(missing) > 3:
                print(f"  {'':22}   and {len(missing) - 3} more")
            all_complete = False
        elif broken:
            print(
                f"  {model:22} BROKEN. {len(broken)}/{len(expected)} files hold no usable values."
            )
            for stem in sorted(broken)[:3]:
                print(f"  {'':22}   broken: {stem}")
            all_complete = False
        else:
            print(f"  {model:22} complete. {len(found)} clips, every file loads.")

    if len(directories) < EXPECTED_MODEL_COUNT:
        print(f"  Only {len(directories)} of {EXPECTED_MODEL_COUNT} models are present.")
        all_complete = False

    return all_complete


def verify_counts(species_list):
    """Count the output of every model. Return True when every one is complete."""
    print("\nCounting the extracted embeddings.")
    print("A traceback above does not mean that the extraction failed.")
    results = [check_species_counts(species) for species in species_list]

    print()
    if all(results):
        print("Every model is complete.")
        return True
    print("One or more models are incomplete. See the report above.")
    print("To recompute one model, run this stage with --models <name>.")
    return False


# =============================================================================
# Entry point
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="Compute the embeddings of all 15 models.")
    parser.add_argument("--species", required=True, choices=CONFIG["species"])
    parser.add_argument(
        "--device",
        default="",
        help="'cuda' or 'cpu'. The script detects the device when this is not set.",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete the earlier output of every model before it is computed.",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Run only these models, separated by commas. The default is every model.",
    )
    parser.add_argument(
        "--repair-checkpoints",
        action="store_true",
        help="Delete the directory of every model whose checkpoint will not open.",
    )
    args = parser.parse_args()

    device = args.device
    if not device:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    # The checkpoint check can be the first use of TensorFlow and of bacpipe.
    with output_to(log_path_for(args.species, "setup")):
        hide_gpu_from_tensorflow()

    set_bacpipe_device(device)
    if not check_checkpoints(repair=args.repair_checkpoints):
        return 1

    wanted = None
    if args.models:
        wanted = [name.strip() for name in args.models.split(",") if name.strip()]
        known = set(BACPIPE_MODELS) | set(SPEECH_MODELS)
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise SystemExit(
                f"Unknown model name(s): {', '.join(unknown)}. "
                f"Known models: {', '.join(sorted(known))}"
            )

    audio_dir = audio_dir_for(args.species)
    print(f"Species: {args.species}", flush=True)
    print(f"Audio:   {audio_dir}", flush=True)
    print(f"Device:  {device}", flush=True)

    if wanted:
        print(f"Models:  {', '.join(wanted)}", flush=True)

    # A model asked for by name always starts from an empty directory.
    clear = args.clear or wanted is not None

    if not run_bacpipe_models(audio_dir, device, wanted, clear):
        return 1
    if not run_speech_models(audio_dir, device, wanted, clear):
        return 1

    if not verify_counts([args.species]):
        return 1

    print("Extraction finished, and every model wrote a file for every clip.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
