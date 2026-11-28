"""Pruebas de datos: el contrato que deben cumplir los datos antes de entrenar."""
import numpy as np
import pytest

from faceverif.data import FaceDataset, make_pairs, split_by_identity
from faceverif.data_checks import DataValidationError, validate_dataset, validate_pairs, validate_splits


def test_clean_dataset_passes(synth):
    r = validate_dataset(synth, expected_shape=(125, 94))
    assert r["passed"], r["errors"]


def test_detects_nan_and_range(synth):
    bad = synth.images.copy()
    bad[0, 0, 0] = np.nan
    bad[1, 0, 0] = 3.0
    r = validate_dataset(FaceDataset(bad, synth.labels, synth.names))
    assert not r["passed"] and len(r["errors"]) >= 2


def test_detects_singleton_identity(synth):
    labels = synth.labels.copy()
    labels[0] = 999
    r = validate_dataset(FaceDataset(synth.images, labels, synth.names))
    assert "identidades con menos de 2 imágenes" in r["errors"]


def test_detects_wrong_shape(synth):
    assert not validate_dataset(synth, expected_shape=(64, 64))["passed"]


def test_splits_have_no_identity_leakage(synth):
    tr, va, te = split_by_identity(synth, 0.3, 0.15, seed=0)
    validate_splits(tr, va, te)
    assert len(tr.labels) + len(va.labels) + len(te.labels) == len(synth.labels)


def test_leakage_is_detected(synth):
    with pytest.raises(DataValidationError):
        validate_splits(synth, synth, synth)


def test_pairs_are_balanced_and_correct(synth):
    a, b, y = make_pairs(synth, 300, "cubrebocas", seed=0)
    validate_pairs(y)
    assert a.shape == b.shape == (300, 125, 94)


def test_unbalanced_pairs_rejected():
    with pytest.raises(DataValidationError):
        validate_pairs(np.array([1] * 80 + [0] * 20))
