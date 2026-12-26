"""Plug-and-play Mexican Spanish text normalization, IPA fixes, and neural take selection for Piper."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

DEFAULT_CUSTOM_DICT_PATH = Path(__file__).resolve().parents[2] / "pronunciaciones.json"


@dataclass
class SpeechSegment:
    """A full sentence ready for continuous VITS synthesis."""

    text: str
    pause_after: str  # "none" | "sentence" | "paragraph"
    emphasized_words: frozenset[int] = frozenset()


_MONTHS_ES = {
    1: "enero",
    2: "febrero",
    3: "marzo",
    4: "abril",
    5: "mayo",
    6: "junio",
    7: "julio",
    8: "agosto",
    9: "septiembre",
    10: "octubre",
    11: "noviembre",
    12: "diciembre",
}

_ABBREV_EXPAND: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bp\.\s*ej\.", re.IGNORECASE), "por ejemplo"),
    (re.compile(r"\bej\.", re.IGNORECASE), "ejemplo"),
    (re.compile(r"\betc\.", re.IGNORECASE), "etcétera"),
    (re.compile(r"\baprox\.", re.IGNORECASE), "aproximadamente"),
    (re.compile(r"\bmáx\.", re.IGNORECASE), "máximo"),
    (re.compile(r"\bmín\.", re.IGNORECASE), "mínimo"),
    (re.compile(r"\bNúm\.", re.IGNORECASE), "número"),
    (re.compile(r"\bDr\.", re.IGNORECASE), "doctor"),
    (re.compile(r"\bDra\.", re.IGNORECASE), "doctora"),
    (re.compile(r"\bSr\.", re.IGNORECASE), "señor"),
    (re.compile(r"\bSra\.", re.IGNORECASE), "señora"),
    (re.compile(r"\bSrta\.", re.IGNORECASE), "señorita"),
    (re.compile(r"\bIng\.", re.IGNORECASE), "ingeniero"),
    (re.compile(r"\bLic\.", re.IGNORECASE), "licenciado"),
    (re.compile(r"\bProf\.", re.IGNORECASE), "profesor"),
    (re.compile(r"\bArq\.", re.IGNORECASE), "arquitecto"),
    (re.compile(r"\bDepto\.", re.IGNORECASE), "departamento"),
    (re.compile(r"\bAv\.", re.IGNORECASE), "avenida"),
    (re.compile(r"\bCol\.", re.IGNORECASE), "colonia"),
    (re.compile(r"\bTel\.", re.IGNORECASE), "teléfono"),
    (re.compile(r"\bpág\.", re.IGNORECASE), "página"),
    (re.compile(r"\bpágs\.", re.IGNORECASE), "páginas"),
    (re.compile(r"\bcap\.", re.IGNORECASE), "capítulo"),
    (re.compile(r"\bart\.", re.IGNORECASE), "artículo"),
    (re.compile(r"\bvol\.", re.IGNORECASE), "volumen"),
]

_ABBREV_PROTECT_RE = re.compile(
    r"\b(Ud|Uds|No|Gral|Mr|Mrs|Ms|vs|v\d+)\.",
    re.IGNORECASE,
)

_UNITS_AFTER_NUM: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(\d)\s*°\s*C\b"), r"\1 grados centígrados"),
    (re.compile(r"(\d)\s*°\s*F\b"), r"\1 grados fahrenheit"),
    (re.compile(r"(\d)\s*kHz\b", re.IGNORECASE), r"\1 kilohercios"),
    (re.compile(r"(\d)\s*MHz\b"), r"\1 megahercios"),
    (re.compile(r"(\d)\s*GHz\b"), r"\1 gigahercios"),
    (re.compile(r"(\d)\s*Hz\b", re.IGNORECASE), r"\1 hercios"),
    (re.compile(r"(\d)\s*ms\b"), r"\1 milisegundos"),
    (re.compile(r"(\d)\s*GB/s\b"), r"\1 gigabytes por segundo"),
    (re.compile(r"(\d)\s*MB/s\b"), r"\1 megabytes por segundo"),
    (re.compile(r"(\d)\s*TB\b"), r"\1 terabytes"),
    (re.compile(r"(\d)\s*GiB\b"), r"\1 gigabytes"),
    (re.compile(r"(\d)\s*GB\b"), r"\1 gigabytes"),
    (re.compile(r"(\d)\s*MiB\b"), r"\1 megabytes"),
    (re.compile(r"(\d)\s*MB\b"), r"\1 megabytes"),
    (re.compile(r"(\d)\s*KB\b"), r"\1 kilobytes"),
    (re.compile(r"(\d)\s*km/h\b", re.IGNORECASE), r"\1 kilómetros por hora"),
    (re.compile(r"(\d)\s*km\b"), r"\1 kilómetros"),
    (re.compile(r"(\d)\s*cm\b"), r"\1 centímetros"),
    (re.compile(r"(\d)\s*mm\b"), r"\1 milímetros"),
    (re.compile(r"(\d)\s*kg\b"), r"\1 kilogramos"),
    (re.compile(r"(\d)\s*([x×])(?=\s|$|[.,;:])", re.IGNORECASE), r"\1 por"),
]

# Wide Unicode emoji & decorative symbol strip (inspired by Supertonic UnicodeProcessor)
_EMOJI_RE = re.compile(
    "["
    "\U0001f600-\U0001f64f"
    "\U0001f300-\U0001f5ff"
    "\U0001f680-\U0001f6ff"
    "\U0001f700-\U0001f77f"
    "\U0001f780-\U0001f7ff"
    "\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff"
    "\U0001fa00-\U0001fa6f"
    "\U0001fa70-\U0001faff"
    "\u2600-\u26ff"
    "\u2700-\u27bf"
    "\U0001f1e6-\U0001f1ff"
    "]+",
    flags=re.UNICODE,
)
_DECORATIVE_SYMBOLS_RE = re.compile(r"[♥☆♡©®™✓✔✗✘★☆→←↑↓⇒⇐\\|]+")

# Unstressed Spanish function words that espeak-ng over-stresses mid-clause.
# Only de-stressed when followed by a space + another word (never at clause end).
_DESTRESS_MIDCLAUSE_RE = re.compile(
    r"(?<!\S)("
    r"ˈes|sˈon|ˈeste|ˈesta|ˈestos|ˈestas|ˈese|ˈesa|ˈesos|ˈesas|"
    r"pˌaɾa|kˌomo|pˌeɾo|ˌaʊnke|sˌoβɾe|ˌentɾe|pˌoɾke|ðˌonde|βˌaxo"
    r")(?= [^\s,.:;!?])"
)

# Long-sentence breath comma insertion before major Spanish discourse connectors
_BREATH_CONNECTOR_RE = re.compile(
    r"(\b\w+\s+){5,}(?=(?:pero|aunque|sin embargo|mientras que|así que)\b)",
    re.IGNORECASE,
)


def load_custom_pronunciations(path: Optional[Path] = None) -> Dict[str, str]:
    """Load editable JSON dictionary mapping words/acronyms to Mexican Spanish spellings."""
    target = path or DEFAULT_CUSTOM_DICT_PATH
    if not target or not Path(target).is_file():
        return {}
    try:
        raw = json.loads(Path(target).read_text(encoding="utf-8"))
        return {
            str(k): str(v)
            for k, v in raw.items()
            if isinstance(k, str) and isinstance(v, str) and not k.startswith("_")
        }
    except Exception:
        return {}


_EMPH_OPEN = "\ue000"
_EMPH_CLOSE = "\ue001"


def strip_markdown_for_tts(text: str, preserve_bold_markers: bool = False) -> str:
    """Clean Markdown syntax so text reads naturally without spelling symbols."""
    t = text
    t = re.sub(r"```[\s\S]*?```", " (bloque de código). ", t)
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"https?://\S+", "un enlace web", t)
    t = re.sub(r"(?m)^\s{0,3}#{1,6}\s+(.+?)\s*$", r"\1.", t)
    if preserve_bold_markers:
        t = re.sub(r"(\*\*|__)(.*?)\1", lambda m: f"{_EMPH_OPEN}{m.group(2)}{_EMPH_CLOSE}", t)
    else:
        t = re.sub(r"(\*\*|__)(.*?)\1", r"\2", t)
    t = re.sub(r"(?<!\w)(\*|_)(?!\s)(.*?)(?<!\s)\1(?!\w)", r"\2", t)
    t = re.sub(r"~~(.*?)~~", r"\1", t)
    t = re.sub(r"(?m)^\s*>\s*", "", t)
    t = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", "", t)
    t = re.sub(r"(?m)^\s*\|?[\s:|-]+\|[\s:|-]*$", "", t)
    t = re.sub(
        r"(?m)^\s*\|(.+)\|\s*$",
        lambda m: ", ".join(c.strip() for c in m.group(1).split("|") if c.strip()) + ".",
        t,
    )
    return t


def _extract_marked_emphasis(chunk: str) -> tuple[str, frozenset[int]]:
    """Strip internal emphasis sentinels and return (clean_chunk, emphasized_word_indices)."""
    if _EMPH_OPEN not in chunk:
        return chunk.replace(_EMPH_CLOSE, ""), frozenset()
    emph: set[int] = set()
    out_words: list[str] = []
    inside = False
    for raw_tok in chunk.split():
        starts = _EMPH_OPEN in raw_tok
        ends = _EMPH_CLOSE in raw_tok
        if starts:
            inside = True
        clean = raw_tok.replace(_EMPH_OPEN, "").replace(_EMPH_CLOSE, "")
        if clean:
            if inside or starts or ends:
                emph.add(len(out_words))
            out_words.append(clean)
        if ends:
            inside = False
    return " ".join(out_words), frozenset(emph)


def _replace_date(m: re.Match[str]) -> str:
    d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if 1 <= d <= 31 and 1 <= mo <= 12:
        month_name = _MONTHS_ES[mo]
        day_str = "primero" if d == 1 else str(d)
        return f"{day_str} de {month_name} de {y}"
    return m.group(0)


def _replace_time(m: re.Match[str]) -> str:
    h, mi = int(m.group(1)), int(m.group(2))
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        return m.group(0)
    if mi == 0:
        return f"{h} horas en punto"
    return f"{h} horas con {mi} minutos"


def _replace_currency(m: re.Match[str]) -> str:
    prefix = (m.group(1) or "").upper()
    whole = m.group(2).replace(",", "")
    cents = m.group(3)
    suffix = (m.group(4) or "").upper()

    if "€" in prefix or suffix == "EUR":
        unit = "euro" if whole == "1" else "euros"
    elif "US" in prefix or suffix == "USD":
        unit = "dólar" if whole == "1" else "dólares"
    elif suffix == "MXN":
        unit = "peso mexicano" if whole == "1" else "pesos mexicanos"
    else:
        unit = "peso" if whole == "1" else "pesos"

    if cents and int(cents) > 0:
        c_val = int(cents)
        c_unit = "centavo" if c_val == 1 else "centavos"
        return f"{whole} {unit} con {c_val} {c_unit}"
    return f"{whole} {unit}"


def normalize_spanish_real_text(
    text: str,
    strip_markdown: bool = True,
    custom_dict: Optional[Dict[str, str]] = None,
    preserve_bold_markers: bool = False,
) -> str:
    """Normalize dates, times, currencies, percentages, units, emojis, symbols, and MX loanwords."""
    t = text
    if strip_markdown:
        t = strip_markdown_for_tts(t, preserve_bold_markers=preserve_bold_markers)

    # Strip emojis & decorative symbols so espeak-ng never reads emoji names aloud
    t = _EMOJI_RE.sub(" ", t)
    t = _DECORATIVE_SYMBOLS_RE.sub(" ", t)
    # Natural Spanish symbol readings
    t = re.sub(r"(?<!\s)@(?!\s)", " arroba ", t)
    t = re.sub(r"\s*&\s*", " y ", t)
    t = t.replace("_", " ")

    t = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", _replace_date, t)
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b(?!:\d)", _replace_time, t)
    t = re.sub(
        r"(US\$|\$|€)\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{2}))?(?:\s*(MXN|USD|EUR))?\b",
        _replace_currency,
        t,
    )
    t = re.sub(
        r"\b(\d+)(?:\.(\d+))?\s*%",
        lambda m: f"{m.group(1)} punto {m.group(2)} por ciento"
        if m.group(2)
        else f"{m.group(1)} por ciento",
        t,
    )
    t = re.sub(r"\b(\d{1,3}),(\d{3})\b", r"\1\2", t)
    t = re.sub(r"\b(\d+)\.(\d+)\b", r"\1 punto \2", t)

    for pat, repl in _UNITS_AFTER_NUM:
        t = pat.sub(repl, t)

    for pat, repl in _ABBREV_EXPAND:
        t = pat.sub(repl, t)

    if custom_dict:
        for word in sorted(custom_dict.keys(), key=len, reverse=True):
            repl = custom_dict[word]
            pat = re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)", re.IGNORECASE)
            t = pat.sub(repl, t)

    return t


def fix_spanish_espeak_phonemes(
    phonemes_str: str, destress_function_words: bool = True
) -> str:
    """Fix espeak-ng (es-419) IPA artifacts and reduce flat function-word over-stressing.

    1. Strip intrusive palatalization 'ʲ' in Spanish hiatuses (mecanografˈiʲa -> mecanografˈia,
       fɾˈiʲo -> fɾˈio).
    2. Convert diaeresis hiatus 'güi'/'güe' (pˌiŋɡuˈino -> pˌiŋɡwˈino, sˌiɣuˈeɲa -> sˌiɣwˈeɲa).
    3. Soften harsh doubled 'jj' (kaɾðˈijjo -> kaɾðˈijo).
    4. De-stress mid-clause Spanish function words so VITS places natural melodic focus on
       content words (nouns, verbs, adjectives).
    """
    phonemes_str = re.sub(r"([ˈˌ]?i)ʲ([aeou])", r"\1\2", phonemes_str)
    phonemes_str = re.sub(r"([ɡɣ])u([ˈˌ]?[ieɛ])", r"\1w\2", phonemes_str)
    phonemes_str = phonemes_str.replace("jj", "j")
    if destress_function_words:
        phonemes_str = _DESTRESS_MIDCLAUSE_RE.sub(
            lambda m: m.group(1).replace("ˈ", "").replace("ˌ", ""), phonemes_str
        )
    return phonemes_str


def _prepare_sentence_for_vits(sentence: str) -> str:
    """Translate punctuation dropped by espeak-ng into native VITS prosodic punctuation.

    Keeping commas, colons, and parentheticals inside ONE continuous VITS pass lets the
    neural network generate a smooth, natural melodic arc across the whole sentence.
    """
    s = sentence.strip()
    # Parentheticals (...) -> comma-bounded asides so VITS breathes naturally in & out
    s = re.sub(r"\s*\(([^()]+)\)\s*", lambda m: f", {m.group(1).strip()}, ", s)
    # Ellipsis (dropped by espeak-ng) -> comma pause if mid-sentence, period at end
    s = re.sub(r"(?:…|\.{3,})\s*$", ".", s)
    s = re.sub(r"\s*(?:…|\.{3,})\s*", ", ", s)
    # Em-dash / en-dash -> comma pause
    s = re.sub(r"\s*[—–]\s*", ", ", s)
    # Guillemets / smart quotes (absent from es_MX phoneme_id_map): drop cleanly
    s = re.sub(r"[«»“”\"„‟•▪▫◦]", "", s)
    # Inverted Spanish marks absent from es_MX phoneme_id_map (keep trailing ! and ?)
    s = s.replace("¡", "").replace("¿", "")
    # Insert gentle breath comma before discourse connectors inside long unpunctuated stretches
    if len(s.split()) >= 14:
        s = _BREATH_CONNECTOR_RE.sub(lambda m: m.group(0).rstrip() + ", ", s)
    # Normalize punctuation spacing & deduplicate adjacent punctuation
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r",\s*([,.;:!?])", r"\1", s)
    s = re.sub(r":\s*,", ":", s)
    s = re.sub(r"^[,;:\s]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Always guarantee terminal punctuation so VITS closes prosody cleanly (Supertonic pattern)
    if s and not re.search(r"[.!?;:,]$", s):
        s += "."
    return s


def _chunk_long_sentence(sentence: str, max_len: int = 280) -> List[str]:
    """Split overlong unpunctuated sentences into balanced VITS-friendly chunks (<= max_len)."""
    if len(sentence) <= max_len:
        return [sentence]
    # Prefer splitting on commas/colons/semicolons first
    parts = re.split(r"(?<=[,:;])\s+", sentence)
    chunks: List[str] = []
    buf = ""
    for part in parts:
        cand = f"{buf} {part}".strip() if buf else part
        if len(cand) <= max_len:
            buf = cand
        else:
            if buf:
                chunks.append(buf)
                buf = part
            else:
                # Fallback: split by words if a single comma-less stretch exceeds max_len
                words = part.split()
                cur = ""
                for w in words:
                    wc = f"{cur} {w}".strip() if cur else w
                    if len(wc) <= max_len:
                        cur = wc
                    else:
                        if cur:
                            chunks.append(cur + ",")
                        cur = w
                buf = cur
    if buf:
        chunks.append(buf)
    return chunks


def split_spanish_segments(
    text: str,
    normalize_spanish: bool = True,
    strip_markdown: bool = True,
    custom_dict: Optional[Dict[str, str]] = None,
    max_chunk_len: int = 280,
) -> List[SpeechSegment]:
    """Normalize Mexican Spanish text and split cleanly into balanced sentences & paragraphs.

    Mid-sentence commas, colons, and parentheticals stay INSIDE each sentence (up to
    max_chunk_len) so VITS synthesizes a continuous melodic arc natively.
    """
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalize_spanish:
        t = normalize_spanish_real_text(
            t,
            strip_markdown=strip_markdown,
            custom_dict=custom_dict,
            preserve_bold_markers=True,
        )

    t = _ABBREV_PROTECT_RE.sub(lambda m: m.group(1) + "\u2060", t)
    paragraphs = [line.strip() for line in t.split("\n") if line.strip()]
    segments: List[SpeechSegment] = []

    for p_idx, para in enumerate(paragraphs):
        is_last_para = p_idx == len(paragraphs) - 1
        para_clean = re.sub(r"^[•▪▫◦\-\*]\s*", "", para).strip()
        if not para_clean:
            continue

        # Drop decorative quote marks before splitting sentences cleanly on . ! ?
        para_unquoted = re.sub(r"[«»“”\"„‟]", "", para_clean)
        raw_sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", para_unquoted)
            if s.strip()
        ]
        # Merge very short adjacent sentences (<30 chars) only if they stay <= max_chunk_len
        # and the first does not end with ? or ! (preserves distinct question/exclaim contours)
        grouped: List[str] = []
        for s in raw_sentences:
            if (
                grouped
                and len(grouped[-1]) < 28
                and not grouped[-1].endswith(("?", "!", ":"))
                and len(grouped[-1]) + 1 + len(s) <= max_chunk_len
            ):
                grouped[-1] = f"{grouped[-1]} {s}"
            else:
                grouped.append(s)

        for s_idx, sent in enumerate(grouped):
            is_last_sent = s_idx == len(grouped) - 1
            sent_restored = sent.replace("\u2060", ".")
            prepared = _prepare_sentence_for_vits(sent_restored)
            if not prepared:
                continue
            sub_chunks = _chunk_long_sentence(prepared, max_len=max_chunk_len)
            for c_idx, chunk in enumerate(sub_chunks):
                is_last_chunk = c_idx == len(sub_chunks) - 1
                if not is_last_chunk:
                    pause = "sentence"
                elif is_last_sent:
                    pause = "none" if is_last_para else "paragraph"
                else:
                    pause = "sentence"
                clean_chunk, emph_words = _extract_marked_emphasis(chunk)
                if clean_chunk:
                    segments.append(SpeechSegment(clean_chunk, pause, emph_words))

    return segments


def compute_adaptive_pause(base_s: float, seg_text: str, enabled: bool = True) -> float:
    """Scale inter-sentence pause subtly (+/-15%) according to sentence length."""
    if base_s <= 0.0 or not enabled:
        return max(0.0, base_s)
    n_words = max(1, len(seg_text.split()))
    factor = 0.88 + 0.24 * min(1.0, max(0.0, (n_words - 4) / 14.0))
    return round(base_s * factor, 4)


def _score_prosody_take(audio: np.ndarray, sample_rate: int, median_len: float) -> float:
    """Fast (~2 ms) pure-NumPy neural prosody scorer for Best-of-N take selection.

    Measures natural F0 pitch expressiveness, clean voicing periodicity, energy dynamics,
    and duration stability — picking the liveliest, cleanest pure-VITS take with zero DSP.
    """
    n = len(audio)
    if n < int(sample_rate * 0.2):
        return 0.0

    # Frame analysis: 30 ms frames, 15 ms hop
    win = int(sample_rate * 0.030)
    hop = int(sample_rate * 0.015)
    n_frames = (n - win) // hop
    if n_frames < 4:
        return 0.0

    # Vectorized framing via stride tricks
    stride = audio.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        audio, shape=(n_frames, win), strides=(hop * stride, stride)
    )
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    speech_thresh = max(0.015, float(np.percentile(frame_rms, 30)) * 0.6)
    active = frames[frame_rms > speech_thresh]
    if len(active) < 4:
        return 0.0

    # FFT autocorrelation for F0 in [85 Hz, 390 Hz]
    nfft = 1 << (2 * win - 1).bit_length()
    windowed = active * np.hanning(win)[None, :]
    spec = np.fft.rfft(windowed, n=nfft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=nfft, axis=1)[:, :win]
    r0 = acf[:, 0:1] + 1e-12
    acf_norm = acf / r0

    lag_min = max(1, int(sample_rate / 390.0))
    lag_max = min(win - 1, int(sample_rate / 85.0))
    band = acf_norm[:, lag_min:lag_max]
    best_rel = np.argmax(band, axis=1)
    peak_val = band[np.arange(len(band)), best_rel]
    lags = best_rel + lag_min

    voiced_mask = peak_val > 0.42
    voicing_ratio = float(np.mean(voiced_mask))
    if np.sum(voiced_mask) < 4:
        return voicing_ratio * 0.5

    f0_hz = sample_rate / lags[voiced_mask].astype(np.float64)
    f0_st = 12.0 * np.log2(f0_hz / 150.0)

    # Ideal expressive Mexican Spanish IQR is ~2.5 to 4.5 semitones
    q25, q75 = np.percentile(f0_st, [25, 75])
    iqr_st = float(q75 - q25)
    # Smooth bell centered at 3.4 semitones (rewards lively pitch, penalizes flat <1.2 or wild >7)
    expressive_score = float(np.exp(-0.5 * ((iqr_st - 3.4) / 1.8) ** 2))

    # Voicing clarity (mean autocorrelation peak on voiced frames)
    clarity_score = float(np.mean(peak_val[voiced_mask]))

    # Natural speech energy dynamics (ratio of p85/p35 RMS on active speech)
    act_rms = frame_rms[frame_rms > speech_thresh]
    dyn = float(np.percentile(act_rms, 85) / (np.percentile(act_rms, 35) + 1e-6))
    dyn_score = float(np.exp(-0.5 * ((min(dyn, 6.0) - 2.4) / 1.4) ** 2))

    # Penalize severe duration outliers (catches rare VITS stalls or rushed clips)
    dur_dev = abs(n - median_len) / max(median_len, 1.0)
    dur_score = max(0.0, 1.0 - 2.5 * max(0.0, dur_dev - 0.12))

    return (
        0.45 * expressive_score
        + 0.25 * clarity_score
        + 0.15 * dyn_score
        + 0.15 * dur_score
    )


def select_best_expressive_take(
    takes: Sequence[np.ndarray], sample_rate: int
) -> np.ndarray:
    """Pick the most naturally expressive, cleanly voiced VITS take among N candidates."""
    if len(takes) <= 1:
        return takes[0]
    median_len = float(np.median([len(t) for t in takes]))
    scores = [_score_prosody_take(t, sample_rate, median_len) for t in takes]
    best_idx = int(np.argmax(scores))
    return takes[best_idx]


def trim_and_fade_audio(
    audio: np.ndarray,
    sample_rate: int,
    silence_threshold: float = 0.004,
    keep_margin_ms: float = 25.0,
    fade_ms: float = 6.0,
) -> np.ndarray:
    """Trim excess leading/trailing dead silence and apply gentle 6 ms cosine fades."""
    if len(audio) == 0:
        return audio

    abs_audio = np.abs(audio)
    above = np.flatnonzero(abs_audio > silence_threshold)
    if len(above) == 0:
        return audio

    margin = int(sample_rate * (keep_margin_ms / 1000.0))
    start = max(0, int(above[0]) - margin)
    end = min(len(audio), int(above[-1]) + margin)
    trimmed = audio[start:end].copy()

    fade_samples = min(int(sample_rate * (fade_ms / 1000.0)), len(trimmed) // 4)
    if fade_samples > 1:
        t = np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)
        trimmed[:fade_samples] *= 0.5 * (1.0 - np.cos(t))
        trimmed[-fade_samples:] *= 0.5 * (1.0 + np.cos(t))

    return trimmed
