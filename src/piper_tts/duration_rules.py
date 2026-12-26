"""Data-driven duration rules, token-anchored noise, and paired buzz detection for Piper VITS.

Designed from empirical measurements on `es_MX-claude-high.onnx` (hop = 256 samples = 11.61 ms):
- Inside `,` / `;` / `:` pause clusters, the cleanest silence (-64.3 dB median, YIN aper 0.76)
  lives in the `' '` (space) token, NOT the punctuation token (-49.3 dB).
- Plain `word_space` clusters occasionally hallucinate phantom mid-phrase pauses (P99 = 32 fr);
  clipping them to P95 (11 fr) removes mid-sentence freezes.
- VITS MAS distributes stressed Spanish vowel nuclei across the triplet `[ˈ, _, V]`
  (median w: ˈ=2.49, _=2.27, V=1.35; core sum=6.02), so stressed lengthening operates on
  the `[ˈ, _, V]` core weighted by `w` and capped by each token's measured P97.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

HOP_LENGTH = 256
SAMPLE_RATE = 22050
MS_PER_FRAME = 1000.0 * HOP_LENGTH / SAMPLE_RATE  # 11.609977... ms

# --- Complete symbol classification covering all 157 Piper phoneme IDs ---
CONTROL_SYMS = {"^", "$"}
BLANK_SYMS = {"_"}
SPACE_SYMS = {" "}
PAUSE_PUNCT_SYMS = {",", ";", ":"}
TERMINAL_PUNCT_SYMS = {".", "!", "?"}
OTHER_PUNCT_SYMS = {"'", "(", ")", "-", '"', "#"}
MARK_SYMS = {"ˈ", "ˌ", "ː", "ˑ", "˞", "ʰ", "ʲ", "ʷ", "ˤ", "↑", "↓"}
VOWEL_SYMS = set("aeiouyæøœɶɐɑɒɔɘəɚɛɜɝɞɤɨɪɯɵɶʉʊʌʏᵻε")
CONTINUANT_SYMS = set("mnɲŋɱɳɴlrɫɬɭɮɹɺɻʀʁsʃʂɕzʒʐʑfxχħhɦçθðβvʋɸʍʎʟʙʝʕʜʢɣɧ")
PLOSIVE_TAP_GLIDE_SYMS = set("ptkbdgɡqcɟɖʈɢʔʡɓɗɠʄʛɾɽⱱjwɥɰǀǁǂǃʘʦX0123456789")

NON_PHONETIC_CLASSES = {"blank", "space", "pause_punct", "terminal_punct", "other_punct"}

# Empirically measured P97/P99 caps for es_MX-claude-high (at length_scale=1.0)
DEFAULT_CAPS = {
    "vowel_stressed_medial_p97": 3.38,
    "vowel_stressed_pre_comma_p97": 3.70,
    "vowel_stressed_sentence_end_p97": 3.34,
    "vowel_unstressed_medial_p97": 3.58,
    "vowel_unstressed_pre_comma_p97": 5.82,
    "vowel_unstressed_sentence_end_p97": 5.26,
    "stress_mark_p97": 4.66,
    "stress_blank_p97": 4.79,
    "continuant_coda_p97": 5.22,
    "pause_space_p99": 28,
    "word_space_cluster_p95": 11,
    "word_space_blank_before_p95": 4,
    "word_space_tok_p95": 7,
}


def classify_symbol(sym: str) -> str:
    """Classify any Piper phoneme symbol (including NFD combining diacritics -> 'mark')."""
    if sym in CONTROL_SYMS:
        return "control"
    if sym in BLANK_SYMS:
        return "blank"
    if sym in SPACE_SYMS:
        return "space"
    if sym in PAUSE_PUNCT_SYMS:
        return "pause_punct"
    if sym in TERMINAL_PUNCT_SYMS:
        return "terminal_punct"
    if sym in OTHER_PUNCT_SYMS:
        return "other_punct"
    if sym in MARK_SYMS:
        return "mark"
    if len(sym) == 1 and unicodedata.category(sym) in ("Mn", "Mc", "Me"):
        return "mark"
    if sym in VOWEL_SYMS or (len(sym) > 1 and all(ch in VOWEL_SYMS for ch in sym)):
        return "vowel"
    if sym in CONTINUANT_SYMS:
        return "continuant"
    if sym in PLOSIVE_TAP_GLIDE_SYMS:
        return "plosive_tap_glide"
    cps = ",".join(f"U+{ord(c):04X}" for c in sym)
    raise ValueError(f"Unclassified phoneme symbol: {sym!r} ({cps})")


def build_phoneme_tables(
    phoneme_id_map: Dict[str, Sequence[int]],
) -> Tuple[Dict[int, str], Dict[int, str]]:
    """Map every phoneme ID in a voice config to (symbol, class)."""
    id_to_sym: Dict[int, str] = {}
    id_to_cls: Dict[int, str] = {}
    for sym, ids in phoneme_id_map.items():
        cls = classify_symbol(sym)
        for pid in ids:
            id_to_sym[int(pid)] = sym
            id_to_cls[int(pid)] = cls
    return id_to_sym, id_to_cls


def allocate(extra: np.ndarray, caps: Optional[np.ndarray] = None) -> np.ndarray:
    """Largest-remainder integer allocation for fractional extra frames.

    - Conserves `round(sum(extra))` (bounded by `sum(caps)` when `caps` is set).
    - Exact zeros when `extra` is all zeros (identity when multipliers == 1.0).
    - Strictly respects per-element non-negative integer `caps` if supplied.
    """
    ex = np.asarray(extra, dtype=np.float64)
    if ex.size == 0:
        return np.zeros(0, dtype=np.int64)
    if np.all(ex <= 0.0):
        return np.zeros(ex.shape, dtype=np.int64)

    ex = np.maximum(ex, 0.0)
    target_total = int(round(float(ex.sum())))
    if caps is not None:
        cap_arr = np.maximum(np.asarray(caps, dtype=np.int64), 0)
        target_total = min(target_total, int(cap_arr.sum()))
    else:
        cap_arr = None

    if target_total <= 0:
        return np.zeros(ex.shape, dtype=np.int64)

    base = np.floor(ex).astype(np.int64)
    if cap_arr is not None:
        base = np.minimum(base, cap_arr)

    rem = target_total - int(base.sum())
    if rem > 0:
        # Rank by fractional remainder descending; skip saturated entries
        frac = ex - np.floor(ex)
        while rem > 0:
            if cap_arr is not None:
                eligible = np.flatnonzero(base < cap_arr)
            else:
                eligible = np.arange(ex.size)
            if eligible.size == 0:
                break
            # Order eligible indices by fractional part (stable tie-break by ex descending)
            order = eligible[np.lexsort((-ex[eligible], -frac[eligible]))]
            take = min(rem, order.size)
            base[order[:take]] += 1
            rem -= take
    elif rem < 0:
        # Rare case when floor sum exceeded target (cannot happen for non-negative ex, guard anyway)
        frac = ex - base
        order = np.argsort(frac)
        for idx in order:
            if rem == 0:
                break
            if base[idx] > 0:
                base[idx] -= 1
                rem += 1

    return base


def compute_edit_margins(
    phoneme_ids: Sequence[int],
    id_to_cls: Dict[int, str],
    id_to_sym: Dict[int, str],
    d0: np.ndarray,
    max_vowel_add: int = 6,
    max_pause_space_d: int = 28,
) -> np.ndarray:
    """Compute per-token noise bank margin (0 on uneditable tokens -> minimal overhead)."""
    n = len(phoneme_ids)
    margins = np.zeros(n, dtype=np.int64)
    for i, pid in enumerate(phoneme_ids):
        cls = id_to_cls[pid]
        sym = id_to_sym[pid]
        if cls == "vowel":
            margins[i] = max_vowel_add
        elif sym == "ˈ":
            margins[i] = 4
        elif cls == "blank":
            # Only blanks right after ˈ (stressed nucleus) can gain frames
            if i > 0 and id_to_sym[phoneme_ids[i - 1]] == "ˈ":
                margins[i] = 4
        elif cls == "continuant":
            margins[i] = 2
        elif cls == "space":
            # Only spaces inside a punctuation pause cluster can gain frames
            prev_is_punct = (i >= 2 and id_to_cls[phoneme_ids[i - 2]] == "pause_punct") or (
                i >= 1 and id_to_cls[phoneme_ids[i - 1]] == "pause_punct"
            )
            if prev_is_punct:
                margins[i] = max(0, max_pause_space_d - int(d0[i]))
    return margins


def anchored_noise(
    d0: np.ndarray,
    d: np.ndarray,
    margin: np.ndarray,
    seed: int,
    channels: int = 192,
) -> np.ndarray:
    """Generate token-anchored standard normal noise `(channels, sum(d))` in float32.

    Because the random bank is sampled in time-major order `(sum(d0 + margin), channels)`,
    editing token `j` (within `0 <= d[j] <= d0[j] + margin[j]`) keeps the noise frames of
    EVERY other token `i != j` bit-for-bit identical.
    """
    d0_i = np.asarray(d0, dtype=np.int64).reshape(-1)
    d_i = np.asarray(d, dtype=np.int64).reshape(-1)
    m_i = np.asarray(margin, dtype=np.int64).reshape(-1)

    if np.any(d_i < 0):
        raise ValueError("Negative durations are not allowed")
    blk = d0_i + m_i
    if np.any(d_i > blk):
        over = np.flatnonzero(d_i > blk)
        raise ValueError(
            f"Edited duration exceeds d0 + margin at token(s) {over.tolist()}: "
            f"d={d_i[over].tolist()} > blk={blk[over].tolist()}"
        )

    bank = np.random.default_rng(seed).standard_normal(
        (int(blk.sum()), channels), dtype=np.float32
    )
    starts = np.concatenate(([0], np.cumsum(blk)[:-1]))
    slices = [bank[int(s) : int(s + n)] for s, n in zip(starts, d_i) if n > 0]
    if not slices:
        return np.zeros((channels, 0), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(slices, axis=0).T, dtype=np.float32)


def anchored_noise_batch(
    d0: np.ndarray,
    d: np.ndarray,
    margin: np.ndarray,
    seeds: Sequence[int],
    channels: int = 192,
) -> np.ndarray:
    """Batch version returning `(K, channels, T)` float32."""
    return np.ascontiguousarray(
        np.stack([anchored_noise(d0, d, margin, int(s), channels) for s in seeds], axis=0),
        dtype=np.float32,
    )


@dataclass
class DurationRuleConfig:
    """Toggleable, data-calibrated prosodic duration rules for es_MX-claude-high."""

    enable_pause_rules: bool = True
    enable_word_space_clip: bool = True
    enable_final_lengthening: bool = True
    enable_emphasis: bool = True

    # Pause cluster targets (frames, 1 fr = 11.61 ms). Safety floors calibrated to model dist.
    comma_min_frames: int = 24      # ~279 ms (safety floor; model P50 is 36 fr)
    semicolon_min_frames: int = 30  # ~348 ms (model P50 is 38 fr)
    colon_min_frames: int = 28      # ~325 ms (model P50 is 36 fr)
    pause_space_cap: int = 28       # model P99 for space inside pause cluster

    # Phantom mid-phrase word-space stall clipping (trigger only on true stalls > 14 fr = 162 ms)
    word_space_trigger_cluster: int = 14
    word_space_max_cluster: int = 10
    word_space_max_blank_before: int = 4
    word_space_max_space: int = 6

    # Pre-pausal final lengthening multipliers (applied on floating `w` via allocate())
    pre_comma_stressed_mult: float = 1.18
    pre_comma_posttonic_mult: float = 1.20
    sentence_end_stressed_mult: float = 1.28
    sentence_end_posttonic_mult: float = 1.30
    coda_continuant_mult: float = 1.12

    # Emphasis (**bold** word stressed nucleus)
    emphasis_stressed_mult: float = 1.35

    # Hard anti-buzz safety bounds
    max_vowel_ratio: float = 1.50
    max_vowel_add_frames: int = 6
    max_core_token_add: int = 3
    max_coda_add_frames: int = 2
    max_sentence_budget_ratio: float = 0.12

    caps: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CAPS))


@dataclass
class DurationEditResult:
    """Result of applying duration rules, with metadata for buzz checks & digital silence."""

    d0: np.ndarray
    d: np.ndarray
    margin: np.ndarray
    # List of (token_index, extra_digital_silence_frames) if pause exceeded pause_space_cap
    digital_silence_spills: List[Tuple[int, int]]
    # Tracked edited spans for paired buzz detection
    edited_vowel_spans: List[Tuple[int, int]]     # inclusive token index spans [lo, hi]
    added_pause_tokens: List[Tuple[int, int]]     # (token_idx, frames_added)
    clipped_word_spaces: List[Tuple[int, int]]    # (cluster_start, frames_removed)


def extract_emphasis_word_indices(raw_text: str) -> Tuple[str, Set[int]]:
    """Strip **bold** markers while recording which whitespace-separated words were emphasized."""
    emphasized: Set[int] = set()
    # Replace **span** with sentinel-tagged tokens so word count matches cleanly
    out_words: List[str] = []
    # Find **...** spans (non-greedy)
    tokens = re.split(r"(\*\*[^*]+\*\*)", raw_text)
    for tok in tokens:
        if not tok:
            continue
        is_bold = tok.startswith("**") and tok.endswith("**") and len(tok) > 4
        inner = tok[2:-2] if is_bold else tok
        for w in inner.split():
            if is_bold:
                emphasized.add(len(out_words))
            out_words.append(w)
    return " ".join(out_words), emphasized


def _find_clusters(
    clss: List[str], syms: List[str]
) -> List[Tuple[int, int, str]]:
    """Find contiguous non-phonetic clusters between phonetic tokens (excluding ^ and $)."""
    n = len(clss)
    clusters: List[Tuple[int, int, str]] = []
    i = 1
    while i < n - 1:
        if clss[i] in NON_PHONETIC_CLASSES:
            j = i
            while j < n - 1 and clss[j] in NON_PHONETIC_CLASSES:
                j += 1
            seg_syms = syms[i:j]
            if "," in seg_syms:
                ctype = "comma"
            elif ";" in seg_syms:
                ctype = "semicolon"
            elif ":" in seg_syms:
                ctype = "colon"
            elif any(p in seg_syms for p in (".", "!", "?")):
                ctype = "sentence_end"
            elif " " in seg_syms:
                ctype = "word_space"
            else:
                ctype = "inter_phoneme_blank"
            if ctype != "inter_phoneme_blank":
                clusters.append((i, j, ctype))
            i = j
        else:
            i += 1
    return clusters


def _find_phonetic_words(clss: List[str]) -> List[Tuple[int, int]]:
    """Return [start, end_excl) token ranges for each phonetic word separated by space/punct."""
    n = len(clss)
    words: List[Tuple[int, int]] = []
    sep = {"space", "pause_punct", "terminal_punct", "control"}
    i = 1
    while i < n - 1:
        if clss[i] in sep or clss[i] == "blank":
            i += 1
            continue
        j = i
        while j < n - 1 and clss[j] not in sep:
            j += 1
        # Trim trailing blank
        end = j
        while end > i and clss[end - 1] == "blank":
            end -= 1
        if end > i:
            words.append((i, end))
        i = j
    return words


def _stressed_core_indices(
    word_lo: int, word_hi: int, clss: List[str], syms: List[str]
) -> Tuple[List[int], Optional[int]]:
    """Locate the last stressed nucleus `[ˈ, _, V]` inside a phonetic word [word_lo, word_hi).

    Returns (core_token_indices, vowel_idx). If no `ˈ` is found, returns ([], None).
    """
    stress_pos = None
    for k in range(word_hi - 1, word_lo - 1, -1):
        if syms[k] == "ˈ":
            stress_pos = k
            break
    if stress_pos is None:
        return [], None

    # Find the first vowel after `ˈ` inside this word
    v_idx = None
    for k in range(stress_pos + 1, word_hi):
        if clss[k] == "vowel":
            v_idx = k
            break
    if v_idx is None:
        return [], None

    core = [stress_pos]
    if stress_pos + 1 < v_idx and syms[stress_pos + 1] == "_":
        core.append(stress_pos + 1)
    core.append(v_idx)
    return core, v_idx


def apply_duration_rules(
    phoneme_ids: Sequence[int],
    w: np.ndarray,
    id_to_sym: Dict[int, str],
    id_to_cls: Dict[int, str],
    cfg: DurationRuleConfig,
    length_scale: float = 1.0,
    emphasized_word_indices: Optional[Set[int]] = None,
    expected_word_count: Optional[int] = None,
) -> DurationEditResult:
    """Compute edited integer durations `d` from Stage A pre-ceil `w`."""
    w1 = np.asarray(w, dtype=np.float64).reshape(-1)
    d0 = np.ceil(w1).astype(np.int64)
    d = d0.copy()
    n = len(phoneme_ids)
    ls = max(float(length_scale), 1e-3)

    syms = [id_to_sym[int(pid)] for pid in phoneme_ids]
    clss = [id_to_cls[int(pid)] for pid in phoneme_ids]
    margin = compute_edit_margins(
        phoneme_ids,
        id_to_cls,
        id_to_sym,
        d0,
        max_vowel_add=cfg.max_vowel_add_frames,
        max_pause_space_d=cfg.pause_space_cap,
    )

    digital_spills: List[Tuple[int, int]] = []
    edited_vowel_spans: List[Tuple[int, int]] = []
    added_pause_tokens: List[Tuple[int, int]] = []
    clipped_word_spaces: List[Tuple[int, int]] = []

    if (
        not cfg.enable_pause_rules
        and not cfg.enable_word_space_clip
        and not cfg.enable_final_lengthening
        and not cfg.enable_emphasis
    ):
        return DurationEditResult(
            d0=d0,
            d=d,
            margin=margin,
            digital_silence_spills=digital_spills,
            edited_vowel_spans=edited_vowel_spans,
            added_pause_tokens=added_pause_tokens,
            clipped_word_spaces=clipped_word_spaces,
        )

    clusters = _find_clusters(clss, syms)
    words = _find_phonetic_words(clss)

    # --- 1. Pause rules (safety floor on , ; : + phantom word_space stall clip) ---
    if cfg.enable_pause_rules or cfg.enable_word_space_clip:
        for cs, ce, ctype in clusters:
            cur_total = int(d[cs:ce].sum())
            if cfg.enable_pause_rules and ctype in ("comma", "semicolon", "colon"):
                target = (
                    cfg.comma_min_frames
                    if ctype == "comma"
                    else (
                        cfg.semicolon_min_frames
                        if ctype == "semicolon"
                        else cfg.colon_min_frames
                    )
                )
                target = int(round(target * ls))
                if cur_total < target:
                    deficit = target - cur_total
                    # Empirically proven cleanest silence carrier (-64.3 dB): `' '` inside cluster.
                    # Only stretch neurally if VITS actually emitted silence there (d0 >= 4) and
                    # never more than 2x its natural d0; route any excess to min-energy digital silence.
                    sp_idxs = [k for k in range(cs, ce) if syms[k] == " "]
                    if sp_idxs:
                        sp_idx = sp_idxs[0]
                        if int(d0[sp_idx]) >= 4:
                            cap_d = min(
                                int(round(cfg.pause_space_cap * ls)),
                                int(d0[sp_idx]) * 2,
                                int(d0[sp_idx] + margin[sp_idx]),
                            )
                            room = max(0, cap_d - int(d[sp_idx]))
                            add_neural = min(deficit, room)
                        else:
                            add_neural = 0
                        if add_neural > 0:
                            d[sp_idx] += add_neural
                            added_pause_tokens.append((sp_idx, add_neural))
                        spill = deficit - add_neural
                        if spill > 0:
                            digital_spills.append((sp_idx, spill))

            elif cfg.enable_word_space_clip and ctype == "word_space":
                trig_cl = int(round(cfg.word_space_trigger_cluster * ls))
                max_cl = int(round(cfg.word_space_max_cluster * ls))
                if cur_total > trig_cl:
                    removed = 0
                    max_bb = int(round(cfg.word_space_max_blank_before * ls))
                    max_sp = int(round(cfg.word_space_max_space * ls))
                    for k in range(cs, ce):
                        if syms[k] == " " and d[k] > max_sp:
                            removed += int(d[k] - max_sp)
                            d[k] = max_sp
                        elif syms[k] == "_" and k + 1 < ce and syms[k + 1] == " " and d[k] > max_bb:
                            removed += int(d[k] - max_bb)
                            d[k] = max_bb
                    # If still above max_cl, proportionally trim largest token in cluster
                    while int(d[cs:ce].sum()) > max_cl:
                        k_max = cs + int(np.argmax(d[cs:ce]))
                        if d[k_max] <= 1:
                            break
                        d[k_max] -= 1
                        removed += 1
                    if removed > 0:
                        clipped_word_spaces.append((cs, removed))

    # --- 2. Final lengthening & Emphasis (computed on floating `w` with global 12% budget) ---
    # Accumulate fractional extra frames + per-token integer caps across speech regions
    extra_speech = np.zeros(n, dtype=np.float64)
    caps_speech = np.zeros(n, dtype=np.int64)
    regions: List[List[int]] = []

    def _p97_cap(idx: int, pos_tag: str) -> int:
        cls = clss[idx]
        sym = syms[idx]
        if sym == "ˈ":
            p97 = cfg.caps["stress_mark_p97"] * ls
            max_add = cfg.max_core_token_add
        elif cls == "blank":
            p97 = cfg.caps["stress_blank_p97"] * ls
            max_add = cfg.max_core_token_add
        elif cls == "continuant":
            p97 = cfg.caps["continuant_coda_p97"] * ls
            max_add = cfg.max_coda_add_frames
        elif cls == "vowel":
            key = f"vowel_{pos_tag}_p97"
            p97 = cfg.caps.get(key, 3.6) * ls
            max_add = cfg.max_vowel_add_frames
        else:
            return 0

        ratio_cap = int(np.floor(d0[idx] * (cfg.max_vowel_ratio - 1.0) + 1e-9))
        # Always allow at least +1 if below P97 and w >= 0.8 (otherwise d0=1 can't gain anything at 1.5x)
        if d0[idx] <= 2 and w1[idx] >= 0.8:
            ratio_cap = max(ratio_cap, 1)
        p97_add = max(0, int(np.floor(p97)) - int(d0[idx]))
        return int(min(max_add, ratio_cap, p97_add, int(margin[idx])))

    def _register_region(indices: List[int], mult: float, pos_tags: Dict[int, str]) -> None:
        if mult <= 1.0 or not indices:
            return
        valid = []
        for idx in indices:
            c = _p97_cap(idx, pos_tags[idx])
            if c > 0 and w1[idx] >= 0.5:
                caps_speech[idx] = max(caps_speech[idx], c)
                extra_speech[idx] = max(extra_speech[idx], w1[idx] * (mult - 1.0))
                valid.append(idx)
        if valid:
            regions.append(valid)

    # Pre-pausal final lengthening: last word before comma/;/:/ or sentence_end
    if cfg.enable_final_lengthening:
        # Map boundary clusters to the immediately preceding phonetic word
        for cs, ce, ctype in clusters:
            if ctype not in ("comma", "semicolon", "colon", "sentence_end"):
                continue
            # Find last word ending <= cs
            prev_words = [w_rng for w_rng in words if w_rng[1] <= cs]
            if not prev_words:
                continue
            wlo, whi = prev_words[-1]
            is_end = ctype == "sentence_end"
            st_mult = cfg.sentence_end_stressed_mult if is_end else cfg.pre_comma_stressed_mult
            pt_mult = cfg.sentence_end_posttonic_mult if is_end else cfg.pre_comma_posttonic_mult
            ctx = "sentence_end" if is_end else "pre_comma"

            core, v_idx = _stressed_core_indices(wlo, whi, clss, syms)
            if core and v_idx is not None:
                # Stressed nucleus [ˈ, _, V]
                pos_tags = {k: f"stressed_{ctx}" for k in core}
                _register_region(core, st_mult, pos_tags)
                edited_vowel_spans.append((core[0], core[-1]))

                # Post-tonic vowels in same final word (after v_idx)
                post_v = [k for k in range(v_idx + 1, whi) if clss[k] == "vowel"]
                if post_v:
                    _register_region(post_v, pt_mult, {k: f"unstressed_{ctx}" for k in post_v})
                    for pv in post_v:
                        edited_vowel_spans.append((pv, pv))
            else:
                # Monosyllabic/unstressed final word: gently lengthen its last vowel
                vs = [k for k in range(wlo, whi) if clss[k] == "vowel"]
                if vs:
                    _register_region([vs[-1]], pt_mult, {vs[-1]: f"unstressed_{ctx}"})
                    edited_vowel_spans.append((vs[-1], vs[-1]))

            # Final coda continuant right before the pause cluster
            last_phon = whi - 1
            if last_phon >= wlo and clss[last_phon] == "continuant":
                _register_region([last_phon], cfg.coda_continuant_mult, {last_phon: "coda"})

    # Emphasis (**bold** words): only apply if phonetic word count matches expected text words
    if (
        cfg.enable_emphasis
        and emphasized_word_indices
        and (expected_word_count is None or len(words) == expected_word_count)
    ):
        for w_idx in sorted(emphasized_word_indices):
            if 0 <= w_idx < len(words):
                wlo, whi = words[w_idx]
                core, v_idx = _stressed_core_indices(wlo, whi, clss, syms)
                if core:
                    pos_tags = {k: "stressed_pre_comma" for k in core}
                    _register_region(core, cfg.emphasis_stressed_mult, pos_tags)
                    edited_vowel_spans.append((core[0], core[-1]))

    # Enforce global 12% sentence speech-frame budget (scale fractional extras if exceeded)
    speech_budget = max(1, int(np.floor(float(d0.sum()) * cfg.max_sentence_budget_ratio)))
    total_requested = float(extra_speech.sum())
    scale_down = min(1.0, speech_budget / total_requested) if total_requested > 0 else 1.0
    if scale_down < 1.0:
        extra_speech *= scale_down

    # Allocate region-by-region with largest-remainder so each region gets exact fair rounding
    # Deduplicate overlapping region indices cleanly
    allocated = np.zeros(n, dtype=np.int64)
    seen_idx: Set[int] = set()
    for reg in regions:
        uniq = [idx for idx in reg if idx not in seen_idx]
        if not uniq:
            continue
        seen_idx.update(uniq)
        idx_arr = np.asarray(uniq, dtype=np.int64)
        add = allocate(extra_speech[idx_arr], caps=caps_speech[idx_arr])
        allocated[idx_arr] = add

    # Final safety guard on global budget
    if int(allocated.sum()) > speech_budget:
        excess = int(allocated.sum()) - speech_budget
        # Trim 1 frame at a time from lowest fractional priority
        nz = np.flatnonzero(allocated > 0)
        order = nz[np.argsort(extra_speech[nz] - np.floor(extra_speech[nz]))]
        for idx in order:
            if excess <= 0:
                break
            allocated[idx] -= 1
            excess -= 1

    d = d + allocated

    return DurationEditResult(
        d0=d0,
        d=d,
        margin=margin,
        digital_silence_spills=digital_spills,
        edited_vowel_spans=edited_vowel_spans,
        added_pause_tokens=added_pause_tokens,
        clipped_word_spaces=clipped_word_spaces,
    )


def apply_digital_silence_spills(
    audio: np.ndarray,
    d: np.ndarray,
    spills: Sequence[Tuple[int, int]],
) -> np.ndarray:
    """Insert clean digital silence at minimum-energy sample inside spilled pause tokens."""
    if not spills:
        return audio
    out = audio.reshape(-1)
    # Process from right to left so earlier sample indices stay valid
    starts = np.concatenate(([0], np.cumsum(d)[:-1])) * HOP_LENGTH
    ends = np.cumsum(d) * HOP_LENGTH
    for tok_idx, extra_fr in sorted(spills, key=lambda x: x[0], reverse=True):
        if extra_fr <= 0:
            continue
        s0 = int(starts[tok_idx])
        s1 = min(len(out), int(ends[tok_idx]))
        if s1 <= s0 + 16:
            cut = min(len(out), s0)
        else:
            # Minimum-energy point in the middle 60% of the pause token
            pad = max(1, (s1 - s0) // 5)
            seg = out[s0 + pad : s1 - pad]
            # 16-sample smoothed envelope
            k = min(16, len(seg))
            env = np.convolve(np.abs(seg), np.ones(k) / k, mode="same")
            cut = s0 + pad + int(np.argmin(env))
        sil = np.zeros(int(extra_fr) * HOP_LENGTH, dtype=out.dtype)
        out = np.concatenate([out[:cut], sil, out[cut:]])
    return out


# --- Paired buzz detector (vowels + pause frames) ---

def yin_pitch_and_aperiodicity(
    sig: np.ndarray, sr: int = SAMPLE_RATE, fmin: float = 80.0, fmax: float = 400.0
) -> Tuple[float, float]:
    """Return (f0_hz_or_nan, min_yin_aperiodicity) for an audio window."""
    n = len(sig)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2 - 1, int(sr / fmin))
    if tau_max <= tau_min + 2:
        return float("nan"), 1.0
    x = sig.astype(np.float64)
    w = n - tau_max
    if w < 16:
        return float("nan"), 1.0
    x0 = x[:w]
    e0 = float(np.sum(x0 * x0))
    cs = np.concatenate(([0.0], np.cumsum(x * x)))
    taus = np.arange(1, tau_max + 1)
    e_tau = cs[taus + w] - cs[taus]
    nfft = 1 << (n + w - 1).bit_length()
    r = np.fft.irfft(np.fft.rfft(x, nfft) * np.conj(np.fft.rfft(x0, nfft)), nfft)
    diff = np.maximum(0.0, e0 + e_tau - 2.0 * r[1 : tau_max + 1])
    cmndf = diff * taus / (np.cumsum(diff) + 1e-12)
    band = cmndf[tau_min - 1 : tau_max]
    if band.size == 0:
        return float("nan"), 1.0
    best_i = int(np.argmin(band))
    aper = float(band[best_i])
    tau = tau_min + best_i
    # Parabolic interpolation around tau
    if 0 < best_i < band.size - 1:
        y0, y1, y2 = band[best_i - 1], band[best_i], band[best_i + 1]
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            tau = tau + (y0 - y2) / denom
    f0 = float(sr / tau) if aper < 0.25 else float("nan")
    return f0, aper


def extract_frame_f0_semitones(
    audio: np.ndarray,
    n_frames: int,
    f0_ref: float = 150.0,
    win_samples: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract frame-aligned F0 (semitones rel. to f0_ref, NaN if unvoiced) & YIN aperiodicity."""
    sig = audio.reshape(-1)
    half = win_samples // 2
    f0_st = np.full(n_frames, np.nan, dtype=np.float64)
    aper_arr = np.ones(n_frames, dtype=np.float64)
    peak = float(np.max(np.abs(sig))) + 1e-9

    for t in range(n_frames):
        center = t * HOP_LENGTH + HOP_LENGTH // 2
        s0 = max(0, center - half)
        s1 = min(len(sig), center + half)
        seg = sig[s0:s1]
        if len(seg) < 400:
            continue
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-15))
        db = 20.0 * np.log10(rms / peak + 1e-12)
        f0, aper = yin_pitch_and_aperiodicity(seg)
        aper_arr[t] = aper
        if db > -45.0 and aper < 0.15 and np.isfinite(f0):
            f0_st[t] = 12.0 * np.log2(f0 / f0_ref)
    return f0_st, aper_arr


@dataclass
class BuzzReport:
    vowel_checks: int = 0
    vowel_buzz_flags: int = 0
    pause_checks: int = 0
    pause_buzz_flags: int = 0
    details: List[str] = field(default_factory=list)


def detect_buzz_paired(
    audio_base: np.ndarray,
    d0: np.ndarray,
    audio_edit: np.ndarray,
    d_edit: np.ndarray,
    edited_vowel_spans: Sequence[Tuple[int, int]],
    added_pause_tokens: Sequence[Tuple[int, int]],
) -> BuzzReport:
    """Paired buzz detector comparing each edited span against its anchored unedited twin."""
    rep = BuzzReport()
    sig0 = audio_base.reshape(-1)
    sig1 = audio_edit.reshape(-1)
    peak1 = float(np.max(np.abs(sig1))) + 1e-9

    T0 = int(d0.sum())
    T1 = int(d_edit.sum())
    f0_0, _ = extract_frame_f0_semitones(sig0, T0)
    f0_1, _ = extract_frame_f0_semitones(sig1, T1)

    starts0 = np.concatenate(([0], np.cumsum(d0)[:-1]))
    ends0 = np.cumsum(d0)
    starts1 = np.concatenate(([0], np.cumsum(d_edit)[:-1]))
    ends1 = np.cumsum(d_edit)

    # 1. Vowel buzz check: span > 15 frames and F0 std < 0.5x twin OR < 0.15 st absolute
    seen_spans = set()
    for lo, hi in edited_vowel_spans:
        if (lo, hi) in seen_spans:
            continue
        seen_spans.add((lo, hi))
        f1_lo, f1_hi = int(starts1[lo]), int(ends1[hi])
        dur1 = f1_hi - f1_lo
        if dur1 <= 15:
            continue
        rep.vowel_checks += 1
        v1 = f0_1[f1_lo:f1_hi]
        v1 = v1[np.isfinite(v1)]
        f0_lo, f0_hi = int(starts0[lo]), int(ends0[hi])
        v0 = f0_0[f0_lo:f0_hi]
        v0 = v0[np.isfinite(v0)]
        if len(v1) < 5:
            continue
        std1 = float(np.std(v1))
        std0 = float(np.std(v0)) if len(v0) >= 3 else 0.5
        if std1 < 0.15 or (std0 > 0.25 and std1 < 0.5 * std0):
            rep.vowel_buzz_flags += 1
            rep.details.append(
                f"VOWEL_BUZZ span=[{lo}..{hi}] dur={dur1}fr std={std1:.2f}st (twin={std0:.2f}st)"
            )

    # 2. Pause buzz check: added pause frames must stay < -50 dB rel. peak & YIN aper > 0.4
    for tok_idx, added_fr in added_pause_tokens:
        if added_fr <= 0:
            continue
        rep.pause_checks += 1
        # Check the added tail frames of that pause token
        f_end = int(ends1[tok_idx])
        f_start = max(int(starts1[tok_idx]), f_end - int(added_fr))
        s0 = f_start * HOP_LENGTH
        s1 = min(len(sig1), f_end * HOP_LENGTH)
        seg = sig1[s0:s1]
        if len(seg) < 64:
            continue
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-15))
        db = float(20.0 * np.log10(rms / peak1 + 1e-12))
        _, aper = yin_pitch_and_aperiodicity(seg) if len(seg) >= 300 else (float("nan"), 1.0)
        if db > -50.0 or aper <= 0.40:
            rep.pause_buzz_flags += 1
            rep.details.append(
                f"PAUSE_BUZZ tok={tok_idx} added={added_fr}fr rms={db:.1f}dB aper={aper:.2f}"
            )

    return rep
