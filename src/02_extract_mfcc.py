#!/usr/bin/env python
"""
02_extract_mfcc.py

PURPOSE
    Compute the three MFCC feature types for every call, and write them in the
    bacpipe layout so that the later stages read them like the embeddings.

    mfcc_lakdari   12 coefficients, as Lakdari et al. (2024). 24 values.
    mfcc_full      20 coefficients and their deltas. 80 values.
    mfcc_cmvn      mfcc_full after mean and variance normalisation within each
                   recording.

    Each call is summarised by the mean and the SD of each coefficient across
    its frames.

USAGE
    python src/02_extract_mfcc.py

INPUT
    config.yaml                                    The MFCC settings.
    data/<species>/metadata/<species>_master.csv
    The audio named in rel_audio_path, below the dataset root.

OUTPUT
    mfcc_results/<species>/embeddings/mfcc___<variant>-<species>/single/
        One .npy file for each call, holding one row.
"""

import argparse

import librosa
import numpy as np

import common

ROOT = common.ROOT
CONFIG = common.CONFIG
MFCC = CONFIG["mfcc"]


def frame_features(path, n_mfcc, deltas):
    """Return the MFCC of one call, with the shape (coefficients, frames).

    A call shorter than two windows is padded with zeros, so that it has enough
    frames for an SD.
    """
    audio, _ = librosa.load(path, sr=MFCC["sample_rate"], mono=True)

    window_samples = int(MFCC["sample_rate"] * MFCC["window_seconds"])
    if audio.size < window_samples * 2:
        audio = np.pad(audio, (0, window_samples * 2 - audio.size))

    features = librosa.feature.mfcc(
        y=audio,
        sr=MFCC["sample_rate"],
        n_mfcc=n_mfcc,
        n_mels=MFCC["n_mels"],
        n_fft=window_samples,
        hop_length=int(MFCC["sample_rate"] * MFCC["hop_seconds"]),
        fmin=MFCC["fmin_hz"],
        fmax=MFCC["fmax_hz"],
    )

    if deltas:
        # The delta width must be odd and must not exceed the frame count.
        width = min(9, max(3, (features.shape[1] // 2) * 2 - 1))
        features = np.vstack([features, librosa.feature.delta(features, width=width)])

    return features


def summarise(features):
    """Return the mean and the SD of each coefficient across frames, as one vector."""
    return np.concatenate([features.mean(axis=1), features.std(axis=1)]).astype(np.float32)


def apply_cmvn(per_clip_features, clip_to_recording):
    """Normalise each recording to zero mean and unit variance.

    The mean and the SD come from every frame of every call in the recording.
    """
    by_recording = {}
    for clip, recording in clip_to_recording.items():
        by_recording.setdefault(recording, []).append(clip)

    normalised = {}
    for clips in by_recording.values():
        pooled = np.hstack([per_clip_features[c] for c in clips])
        mean = pooled.mean(axis=1, keepdims=True)
        sd = pooled.std(axis=1, keepdims=True) + 1e-8
        for clip in clips:
            normalised[clip] = (per_clip_features[clip] - mean) / sd
    return normalised


def clips_for(species):
    """Return (stem, recording_id, audio path) for every call of one species."""
    master = common.read_master(species)

    data = common.resolve_data()
    rows, missing = [], 0
    for _, record in master.iterrows():
        # rel_audio_path starts with "data/". The dataset root may be the
        # package root or the data directory inside it.
        relative = record["rel_audio_path"]
        audio_path = next(
            (p for p in (data.parent / relative, data / relative) if p.is_file()), None
        )
        if audio_path is None:
            missing += 1
            continue
        rows.append((record["original_stem"], record["recording_id"], audio_path))

    if missing:
        raise SystemExit(
            f"{missing} of {len(master)} clip(s) are absent from {data}. "
            "Run stage 0, which names every missing file."
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compute the MFCC baseline features.")
    parser.add_argument(
        "--species", default="", help="Process one species only. Default: every species."
    )
    args = parser.parse_args()

    species_list = [args.species] if args.species else CONFIG["species"]

    for species in species_list:
        rows = clips_for(species)
        print(f"{species}: {len(rows)} clips")

        clip_to_recording = {stem: recording for stem, recording, _ in rows}

        for variant, settings in MFCC["variants"].items():
            frames = {
                stem: frame_features(path, settings["n_mfcc"], settings["deltas"])
                for stem, _, path in rows
            }

            if settings["cmvn"]:
                frames = apply_cmvn(frames, clip_to_recording)

            out_dir = (
                ROOT
                / "mfcc_results"
                / species
                / "embeddings"
                / f"mfcc___{variant}-{species}"
                / "single"
            )
            out_dir.mkdir(parents=True, exist_ok=True)

            for stem, _, _ in rows:
                vector = summarise(frames[stem])
                np.save(out_dir / f"{stem}_{variant}.npy", vector[None, :])

            dimension = summarise(next(iter(frames.values()))).shape[0]
            print(f"  {variant}: {len(rows)} files, {dimension} values for each clip")


if __name__ == "__main__":
    main()
