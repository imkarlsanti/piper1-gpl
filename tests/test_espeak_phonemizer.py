import os
import subprocess
import sys
from pathlib import Path

from piper_tts.phonemize_espeak import ESPEAK_DATA_DIR, EspeakPhonemizer

from . import EN_US_VOWEL_CLUSTERS

_INITIALIZE_SCRIPT = """
import sys
from piper_tts.phonemize_espeak import EspeakPhonemizer
EspeakPhonemizer(sys.argv[1])
"""


def test_phonemize() -> None:
    """Sanity check for phonemizer."""
    phonemizer = EspeakPhonemizer()
    assert phonemizer.phonemize("en-us", "test") == [
        ["t", "ˈ", "ɛ", "s", "t"],
    ]


def test_vowel_clusters() -> None:
    """Test merging vowel clusters (diphthongs)."""
    phonemizer = EspeakPhonemizer()

    # my
    assert phonemizer.phonemize("en-us", "my") == [
        ["m", "ˈ", "a", "ɪ"],
    ]
    assert phonemizer.phonemize("en-us", "my", vowel_clusters=EN_US_VOWEL_CLUSTERS) == [
        ["m", "ˈ", "aɪ"],
    ]

    # cow
    assert phonemizer.phonemize("en-us", "cow") == [
        ["k", "ˈ", "a", "ʊ"],
    ]
    assert phonemizer.phonemize(
        "en-us", "cow", vowel_clusters=EN_US_VOWEL_CLUSTERS
    ) == [
        ["k", "ˈ", "aʊ"],
    ]

    # toy
    assert phonemizer.phonemize("en-us", "toy") == [
        ["t", "ˈ", "ɔ", "ɪ"],
    ]
    assert phonemizer.phonemize(
        "en-us", "toy", vowel_clusters=EN_US_VOWEL_CLUSTERS
    ) == [
        ["t", "ˈ", "ɔɪ"],
    ]

    # day
    assert phonemizer.phonemize("en-us", "day") == [
        ["d", "ˈ", "e", "ɪ"],
    ]
    assert phonemizer.phonemize(
        "en-us", "day", vowel_clusters=EN_US_VOWEL_CLUSTERS
    ) == [
        ["d", "ˈ", "eɪ"],
    ]

    # no
    assert phonemizer.phonemize("en-us", "no") == [
        ["n", "ˈ", "o", "ʊ"],
    ]
    assert phonemizer.phonemize("en-us", "no", vowel_clusters=EN_US_VOWEL_CLUSTERS) == [
        ["n", "ˈ", "oʊ"],
    ]


def test_vowel_clusters_without_terminator() -> None:
    """Clusters are merged even when text has no final sentence terminator."""
    phonemizer = EspeakPhonemizer()

    # "my" with no punctuation still merges the trailing diphthong.
    assert phonemizer.phonemize("en-us", "my", vowel_clusters=EN_US_VOWEL_CLUSTERS) == [
        ["m", "ˈ", "aɪ"],
    ]


def test_phonemizers_share_one_initialization() -> None:
    """Creating another phonemizer must not re-initialize espeak-ng under the
    first. Re-initializing freed the phoneme tables the current voice pointed
    into, so the next phonemize() read freed memory; under valgrind that was
    hundreds of invalid reads, and on CI a segfault."""
    first = EspeakPhonemizer()
    expected = first.phonemize("lt", "Labas, mama.")

    for _ in range(3):
        assert EspeakPhonemizer().phonemize("lt", "Labas, mama.") == expected

    assert first.phonemize("lt", "Labas, mama.") == expected


def test_switching_data_directory() -> None:
    """A different data directory tears espeak-ng down before initializing it
    again, rather than reloading over live state."""
    expected = EspeakPhonemizer().phonemize("en-us", "test")

    # Same directory, spelled differently, so the bridge sees a new one.
    other = EspeakPhonemizer(str(ESPEAK_DATA_DIR) + os.sep)
    assert other.phonemize("en-us", "test") == expected

    assert EspeakPhonemizer().phonemize("en-us", "test") == expected


def test_long_espeak_data_dir(tmp_path: Path) -> None:
    """Data dir is used as given, even when its path is long."""
    # espeak-ng sizes its data path buffer at 160 bytes off Linux and silently
    # falls back to the build-time default when the path does not fit.
    data_dir = tmp_path / ("d" * 200)
    data_dir.mkdir()

    # The directory is empty, so espeak-ng must fail on this exact path.
    # It exits the process on failure, hence the subprocess.
    result = subprocess.run(
        [sys.executable, "-c", _INITIALIZE_SCRIPT, str(data_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert str(data_dir) in result.stderr


def test_kyrgyz_ipa_placeholders_patched() -> None:
    """ph_kyrgyz writes tS dZ S N X as ASCII; CMakeLists.txt patches them out.

    Uzbek imports ky/tS for "ch", so without the patch "choy" phonemizes to
    t S ˈ ɑ j and the `S` (not in the phoneme id map) is dropped in training.
    """
    phonemizer = EspeakPhonemizer()
    assert phonemizer.phonemize("uz", "choy") == [["t", "ʃ", "ˈ", "ɑ", "j"]]

    (kyrgyz,) = phonemizer.phonemize("ky", "чай жол шаар аң хат")
    assert not {"S", "Z", "N", "X"} & set(kyrgyz)
    assert {"ʃ", "ʒ", "ŋ", "χ"} <= set(kyrgyz)


def test_get_phonemes_does_not_leak_clauses() -> None:
    """Each clause tuple is referenced only by the returned list.

    espeakbridge used to keep an extra reference to every clause it returned,
    so long-running servers grew without bound (issue #421). The baseline is a
    tuple built in Python and held the same way, so the check does not depend
    on how a given CPython version counts references.
    """
    from piper_tts import espeakbridge

    EspeakPhonemizer()  # initializes espeak-ng
    espeakbridge.set_voice("en-us")

    clauses = espeakbridge.get_phonemes("Hello, world. Is this a test? Yes!")
    assert len(clauses) > 1

    for clause in clauses:
        baseline_list = [(clause[0], clause[1], clause[2])]
        baseline = baseline_list[0]
        assert sys.getrefcount(clause) == sys.getrefcount(baseline)


def test_clause_that_is_not_a_sentence_end(monkeypatch) -> None:
    """espeak-ng ends a clause at the dot of an abbreviation ("Mr.") but does not
    mark it as a sentence end; its words must not run into the next clause's."""
    from piper_tts import espeakbridge

    monkeypatch.setattr(
        espeakbridge,
        "get_phonemes",
        lambda text: [("mˈɪstə", "", False), ("smˈɪθ kˈeɪm", ".", True)],
    )
    assert EspeakPhonemizer().phonemize("en-us", "Mr. Smith came.") == [
        list("mˈɪstə smˈɪθ kˈeɪm."),
    ]


def test_words_stay_apart_after_an_ellipsis() -> None:
    """espeak-ng ends a clause at "…" with no terminator and no sentence end.

    The phonemizer used to join that clause straight to the next one, so
    "still… Anna" became one word, stˈɪlˈænə (#291).
    """
    sentences = EspeakPhonemizer().phonemize("en-us", "I was still… Anna came.")
    assert "stˈɪl ˈænə" in "".join(sentences[0])


def test_legacy_spanish_ipa_normalization() -> None:
    """Legacy 1.0.0 Spanish voices did not train on espeak-ng's hiatus ``ʲ``."""
    phonemizer = EspeakPhonemizer()

    # Default behavior keeps raw espeak-ng phonemes untouched.
    raw = "".join(phonemizer.phonemize("es-419", "mecanografía, frío, pingüino.")[0])
    assert "ˈiʲa" in raw
    assert "ˈiʲo" in raw
    assert "ɡuˈi" in raw

    # With normalize_legacy_spanish=True, hiatus ʲ is stripped and güi/güe uses a w glide.
    fixed = "".join(
        phonemizer.phonemize(
            "es-419",
            "mecanografía, tipografías, frío, pingüino, cigüeña, guía, guerra.",
            normalize_legacy_spanish=True,
        )[0]
    )
    assert "ʲ" not in fixed
    assert "ˈia" in fixed
    assert "ˈio" in fixed
    assert "ɡwˈi" in fixed
    assert "ɣwˈe" in fixed
    # Unrelated words without diaeresis remain intact.
    assert "ɡˈia" in fixed
    assert "ɡˈɛra" in fixed or "ɡˈera" in fixed


def test_voice_auto_enables_legacy_spanish_ipa_only_when_needed() -> None:
    """PiperVoice enables the Spanish hiatus fix for 1.0.0 voices, not 1.5+ voices."""
    from piper_tts import PiperVoice

    test_voice_path = Path(__file__).parent / "test_voice.onnx"

    legacy_voice = PiperVoice.load(test_voice_path)
    legacy_voice.config.espeak_voice = "es-419"
    legacy_voice.config.piper_version = "1.0.0"
    legacy_voice.config.phoneme_counts = None
    assert "ʲ" not in "".join(legacy_voice.phonemize("mecanografía y frío.")[0])

    modern_voice = PiperVoice.load(test_voice_path)
    modern_voice.config.espeak_voice = "es-419"
    modern_voice.config.piper_version = "1.5.0"
    modern_voice.config.phoneme_counts = {"ʲ": 297, "i": 2324, "a": 5000}
    assert "ʲ" in "".join(modern_voice.phonemize("mecanografía y frío.")[0])

    zero_count_voice = PiperVoice.load(test_voice_path)
    zero_count_voice.config.espeak_voice = "es"
    zero_count_voice.config.piper_version = "1.5.0"
    zero_count_voice.config.phoneme_counts = {"i": 2324, "a": 5000}
    assert "ʲ" not in "".join(zero_count_voice.phonemize("mecanografía y frío.")[0])
