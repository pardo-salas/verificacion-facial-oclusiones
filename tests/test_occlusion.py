import numpy as np
import pytest

from faceverif.occlusion import CONDITIONS, add_glasses, add_mask, apply_condition, augment


def test_mask_only_changes_lower_face(synth):
    img = synth.images[0]
    out = add_mask(img, np.random.default_rng(0))
    h = img.shape[0]
    assert np.allclose(out[: int(h * 0.45)], img[: int(h * 0.45)])
    assert not np.allclose(out[int(h * 0.7):], img[int(h * 0.7):])


def test_glasses_only_change_eye_band(synth):
    img = synth.images[1]
    out = add_glasses(img, np.random.default_rng(0))
    h = img.shape[0]
    assert np.allclose(out[int(h * 0.6):], img[int(h * 0.6):])
    assert not np.allclose(out[int(h * 0.28):int(h * 0.44)], img[int(h * 0.28):int(h * 0.44)])


@pytest.mark.parametrize("cond", CONDITIONS)
def test_conditions_keep_shape_and_range(synth, cond):
    out = apply_condition(synth.images[2], cond, np.random.default_rng(1))
    assert out.shape == synth.images[2].shape
    assert out.min() >= 0 and out.max() <= 1


def test_unknown_condition_fails(synth):
    with pytest.raises(ValueError):
        apply_condition(synth.images[0], "casco", np.random.default_rng(0))


def test_augment_multiplies_by_conditions(synth):
    x, y = augment(synth.images[:10], synth.labels[:10], np.random.default_rng(0))
    assert len(x) == 10 * len(CONDITIONS) and len(y) == len(x)


def test_low_light_augmentation_adds_darker_copy(synth):
    x, _ = augment(synth.images[:10], synth.labels[:10], np.random.default_rng(0), low_light=True)
    assert len(x) == 10 * (len(CONDITIONS) + 1)
    assert x[-10:].mean() < synth.images[:10].mean()
