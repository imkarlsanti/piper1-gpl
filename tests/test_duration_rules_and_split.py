"""Unit tests for Phase 1-2 duration rules, anchored noise, and phoneme classification."""

import unicodedata

import numpy as np
import pytest

from piper_tts.duration_rules import (
    DurationRuleConfig,
    allocate,
    anchored_noise,
    apply_duration_rules,
    build_phoneme_tables,
    classify_symbol,
    extract_emphasis_word_indices,
)
from piper_tts.phoneme_ids import DEFAULT_PHONEME_ID_MAP
from piper_tts.spanish_prosody import split_spanish_segments


def test_all_default_phoneme_ids_classified_including_nfd_marks() -> None:
    id2s, id2c = build_phoneme_tables(DEFAULT_PHONEME_ID_MAP)
    assert len(id2c) >= 100
    for sym in DEFAULT_PHONEME_ID_MAP:
        cls = classify_symbol(sym)
        if len(sym) == 1 and unicodedata.category(sym) in ("Mn", "Mc", "Me"):
            assert cls == "mark"


def test_allocate_invariants_and_caps() -> None:
    assert np.array_equal(allocate(np.zeros(8)), np.zeros(8, dtype=np.int64))
    rng = np.random.default_rng(1234)
    for _ in range(250):
        extra = rng.uniform(0.0, 4.0, size=10)
        caps = rng.integers(0, 4, size=10)
        uncapped = allocate(extra)
        assert int(uncapped.sum()) == int(round(float(extra.sum())))
        capped = allocate(extra, caps=caps)
        assert np.all(capped >= 0)
        assert np.all(capped <= caps)
        assert int(capped.sum()) == min(int(round(float(extra.sum()))), int(caps.sum()))


def test_anchored_noise_invariance_under_single_token_edit() -> None:
    d0 = np.array([2, 3, 2, 4, 2, 3], dtype=np.int64)
    margin = np.array([0, 4, 0, 4, 0, 0], dtype=np.int64)
    d1 = d0.copy()
    d1[1] += 2  # edit token 1 only

    n0 = anchored_noise(d0, d0, margin, seed=77, channels=16)
    n1 = anchored_noise(d0, d1, margin, seed=77, channels=16)

    # Token 0 (frames 0..2) must be bit-identical
    assert np.array_equal(n0[:, 0:2], n1[:, 0:2])
    # Tokens 2..5 (after token 1) must be bit-identical despite shifted absolute frame index
    assert np.array_equal(n0[:, 5:], n1[:, 7:])


def test_duration_rules_off_identity_and_phantom_stall_clip() -> None:
    id2s, id2c = build_phoneme_tables(DEFAULT_PHONEME_ID_MAP)
    # Build synthetic sequence: ^ _ a _ ' ' _ o _ , _ ' ' _ e $
    syms = ["^", "_", "a", "_", " ", "_", "ˈ", "_", "o", "_", ",", "_", " ", "_", "e", "$"]
    ids = [DEFAULT_PHONEME_ID_MAP[s][0] for s in syms]
    # Include a 28-frame phantom stall on mid-phrase word_space (tokens 3,4,5)
    # and a short 10-frame comma cluster (tokens 9..13) with d0[' ']=4
    w = np.array([4.0, 1.0, 2.0, 18.0, 8.0, 2.0, 2.5, 2.2, 1.5, 1.0, 2.0, 1.0, 4.0, 2.0, 2.0, 4.0])

    off = DurationRuleConfig(False, False, False, False)
    res_off = apply_duration_rules(ids, w, id2s, id2c, off)
    assert np.array_equal(res_off.d, res_off.d0)

    on = DurationRuleConfig(True, True, True, True)
    res_on = apply_duration_rules(ids, w, id2s, id2c, on)
    # Phantom word_space stall (28 fr) must be clipped <= 10 fr
    assert int(res_on.d[3:6].sum()) <= 10
    assert len(res_on.clipped_word_spaces) == 1
    # Short comma cluster must be topped up via `' '` (and spillover if > 2x d0)
    assert int(res_on.d[9:14].sum()) + sum(f for _, f in res_on.digital_silence_spills) >= 24


def test_emphasis_marker_preservation_in_spanish_segments() -> None:
    stripped, emph = extract_emphasis_word_indices("Este cambio es **muy bueno** hoy.")
    assert stripped == "Este cambio es muy bueno hoy."
    assert emph == {3, 4}

    segs = split_spanish_segments("En realidad, este cambio es **fundamental** para mejorar.")
    assert len(segs) == 1
    assert "**" not in segs[0].text
    assert 5 in segs[0].emphasized_words
