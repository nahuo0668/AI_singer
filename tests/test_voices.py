"""Tests for the voice library: recipes, dual-axis weights and blending math."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_singer.voices import VoiceLibrary
from ai_singer.voices.library import Seed, Voice, blend_vectors, slerp


# ---------------------------------------------------------------- blending math
def test_slerp_endpoints_are_exact():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert np.allclose(slerp(a, b, 0.0), a, atol=1e-6)
    assert np.allclose(slerp(a, b, 1.0), b, atol=1e-6)


def test_slerp_preserves_norm():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=16), rng.normal(size=16)
    for t in (0.1, 0.25, 0.5, 0.9):
        assert math.isclose(float(np.linalg.norm(slerp(a, b, t))), 1.0, abs_tol=1e-6)


def test_slerp_midpoint_bisects_angle():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    mid = slerp(a, b, 0.5)
    assert np.allclose(mid, [math.sqrt(0.5), math.sqrt(0.5)], atol=1e-6)


def test_slerp_collinear_falls_back_to_lerp():
    a, b = np.array([1.0, 0.0]), np.array([1.0, 0.0])
    assert np.allclose(slerp(a, b, 0.5), a, atol=1e-6)


def test_blend_vectors_normalises_and_follows_weights():
    v = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    out = blend_vectors(v, [1.0, 0.0], "slerp")
    assert np.allclose(out, [1.0, 0.0], atol=1e-6)
    # weights need not sum to one
    a = blend_vectors(v, [3.0, 1.0], "lerp")
    b = blend_vectors(v, [0.75, 0.25], "lerp")
    assert np.allclose(a, b, atol=1e-6)


def test_blend_vectors_rejects_bad_input():
    with pytest.raises(ValueError):
        blend_vectors([], [])
    with pytest.raises(ValueError):
        blend_vectors([np.ones(4)], [1.0, 2.0])
    with pytest.raises(ValueError):
        blend_vectors([np.ones(4)], [1.0], mode="nope")


def test_all_modes_return_unit_vectors():
    rng = np.random.default_rng(3)
    v = [rng.normal(size=8) for _ in range(4)]
    for mode in ("slerp", "lerp", "attention"):
        out = blend_vectors(v, [1.0, 0.5, 0.5, 0.2], mode)
        assert math.isclose(float(np.linalg.norm(out)), 1.0, abs_tol=1e-6), mode


# ---------------------------------------------------------------- library
def test_create_single_has_one_full_seed(library):
    v = library.create_single("Luna")
    assert len(v.seeds) == 1
    assert v.seeds[0].timbre == 1.0 and v.seeds[0].style == 1.0
    assert not v.is_blend


def test_new_seed_defaults_to_point_two(library):
    library.create_single("Luna")
    library.create_single("Stella")
    blend = library.create_blend("Mix", "Luna")
    blend = library.add_seed("Mix", "Stella")
    last = blend.seeds[-1]
    assert last.timbre == pytest.approx(0.2) and last.style == pytest.approx(0.2)


def test_add_seed_rejects_duplicate(library):
    library.create_single("Luna")
    library.create_single("Stella")
    library.create_blend("Mix", "Luna")
    library.add_seed("Mix", "Stella")
    with pytest.raises(ValueError):
        library.add_seed("Mix", "Stella")


def test_link_forces_style_to_follow_timbre(library):
    library.create_single("Luna")
    library.create_single("Stella")
    library.create_blend("Mix", "Luna")
    v = library.add_seed("Mix", "Stella", timbre=0.7, style=0.1, link=True)
    s = v.seeds[-1]
    assert s.style == s.timbre == pytest.approx(0.7)


def test_set_seed_validates_range(library):
    library.create_single("Luna")
    with pytest.raises(ValueError):
        library.set_seed("Luna", library.get("Luna").seeds[0].ref, timbre=1.5)


def test_remove_last_seed_is_refused(library):
    library.create_single("Luna")
    ref = library.get("Luna").seeds[0].ref
    with pytest.raises(ValueError):
        library.remove_seed("Luna", ref)


def test_condition_collapses_recipe(library):
    library.create_single("Luna")
    cond = library.condition("Luna")
    assert cond["timbre"].shape == cond["style"].shape
    assert math.isclose(float(np.linalg.norm(cond["timbre"])), 1.0, abs_tol=1e-6)
    assert cond["seeds"] == ["Luna"]


def test_condition_is_deterministic(library):
    library.create_single("Luna")
    a, b = library.condition("Luna"), library.condition("Luna")
    assert np.allclose(a["timbre"], b["timbre"])


def test_voice_validate_rejects_empty_recipe():
    with pytest.raises(ValueError):
        Voice(name="x", seeds=[]).validate()


def test_voice_validate_rejects_duplicate_seed_refs():
    s = Seed(ref="seed:1", name="a")
    with pytest.raises(ValueError):
        Voice(name="x", seeds=[s, Seed(ref="seed:1", name="b")]).validate()


def test_voice_roundtrip_dict():
    v = Voice(name="Luna", seeds=[Seed(ref="seed:1", name="Luna")])
    again = Voice.from_dict(v.to_dict())
    assert again.name == v.name and again.seeds[0].ref == v.seeds[0].ref


def test_library_persists_across_instances(tmp_path):
    root = tmp_path / "voices"
    VoiceLibrary(root=root).create_single("Luna")
    assert VoiceLibrary(root=root).get("Luna") is not None


def test_library_stats(library):
    library.create_single("Luna")
    library.create_single("Stella", kind="cloned")
    stats = library.stats()
    assert stats["count"] == 2 and stats["cloned"] == 1


def test_corrupt_entry_does_not_break_listing(library):
    library.create_single("Luna")
    (library.root / "broken.json").write_text("{not json", encoding="utf-8")
    assert [v.name for v in library.list()] == ["Luna"]
