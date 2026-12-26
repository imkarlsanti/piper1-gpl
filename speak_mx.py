"""CLI plug-and-play para Piper español mexicano (descarga automática de es_MX-claude-high)."""

import argparse
import shutil
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

from piper_tts import PiperVoice
from piper_tts.config import SynthesisConfig

VOICE_BASE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/es/es_MX/claude/high/"
)
DEFAULT_VOICE_DIR = Path(__file__).parent / "voices"
DEFAULT_MODEL = DEFAULT_VOICE_DIR / "es_MX-claude-high.onnx"


def _ensure_model(model_path: Path) -> Path:
    if model_path.is_file() and Path(f"{model_path}.json").is_file():
        return model_path
    if model_path == DEFAULT_MODEL:
        DEFAULT_VOICE_DIR.mkdir(parents=True, exist_ok=True)
        for fname in ("es_MX-claude-high.onnx", "es_MX-claude-high.onnx.json"):
            dst = DEFAULT_VOICE_DIR / fname
            if not dst.is_file():
                print(f"Descargando {fname}...", file=sys.stderr, flush=True)
                urllib.request.urlretrieve(VOICE_BASE_URL + fname, dst)
        return model_path
    raise FileNotFoundError(f"No se encontró el modelo: {model_path}")


def _open_audio_player(sample_rate: int) -> subprocess.Popen[bytes]:
    if shutil.which("pw-play"):
        cmd = [
            "pw-play",
            "--rate",
            str(sample_rate),
            "--channels",
            "1",
            "--format",
            "s16",
            "-",
        ]
    elif shutil.which("aplay"):
        cmd = [
            "aplay",
            "-q",
            "-r",
            str(sample_rate),
            "-c",
            "1",
            "-f",
            "S16_LE",
            "-t",
            "raw",
            "-",
        ]
    else:
        raise RuntimeError("No se encontró pw-play ni aplay para reproducir en vivo.")
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Piper español MX plug-and-play")
    parser.add_argument("text", nargs="?", help="Texto a leer (o usa --file / stdin)")
    parser.add_argument("-f", "--file", type=Path, help="Archivo UTF-8 de entrada")
    parser.add_argument(
        "-o", "--out", type=Path, default=Path("piper_mx.wav"), help="WAV de salida"
    )
    parser.add_argument(
        "--play", action="store_true", help="Reproducir en vivo (PipeWire/ALSA)"
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=1,
        help="Tomas neuronales VITS por oración (default: 1 = rápido con reglas de duración)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Semilla fija para salida 100% reproducible",
    )
    parser.add_argument(
        "--no-duration-rules",
        action="store_true",
        help="Desactivar cirugía ONNX y reglas de duración",
    )
    parser.add_argument("-m", "--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--raw", action="store_true", help="Modo Piper original")
    args = parser.parse_args()

    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        text = sys.stdin.read()

    model_path = _ensure_model(args.model)

    t0 = time.perf_counter()
    voice = PiperVoice.load(
        str(model_path),
        preload_split=(not args.raw and not args.no_duration_rules),
    )
    t_load = time.perf_counter() - t0

    cfg = (
        SynthesisConfig(
            length_scale=1.0,
            noise_scale=0.667,
            noise_w_scale=0.8,
            sentence_silence=0.0,
            paragraph_silence=0.0,
            smart_pauses=False,
            fix_spanish_ipa=False,
            best_of=1,
            use_duration_rules=False,
            normalize_spanish=False,
        )
        if args.raw
        else SynthesisConfig(
            best_of=args.best_of,
            use_duration_rules=not args.no_duration_rules,
            seed=args.seed,
        )
    )

    t1 = time.perf_counter()
    ttfa = None
    total_frames = 0
    sr = voice.config.sample_rate

    if args.play:
        proc = _open_audio_player(sr)
        assert proc.stdin is not None
        try:
            for chunk in voice.synthesize(text, syn_config=cfg):
                if ttfa is None:
                    ttfa = time.perf_counter() - t1
                data = chunk.audio_int16_bytes
                total_frames += len(data) // 2
                proc.stdin.write(data)
                proc.stdin.flush()
        finally:
            proc.stdin.close()
            proc.wait()
        audio_s = total_frames / sr
        print(
            f"PLAY OK | load={t_load:.2f}s | TTFA={(ttfa or 0)*1000:.0f}ms | audio={audio_s:.2f}s"
        )
    else:
        with wave.open(str(args.out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            for chunk in voice.synthesize(text, syn_config=cfg):
                if ttfa is None:
                    ttfa = time.perf_counter() - t1
                data = chunk.audio_int16_bytes
                total_frames += len(data) // 2
                wf.writeframes(data)
        t_gen = time.perf_counter() - t1
        audio_s = total_frames / sr
        print(
            f"OK: {args.out} | load={t_load:.2f}s | gen={t_gen:.2f}s | "
            f"TTFA={(ttfa or 0)*1000:.0f}ms | audio={audio_s:.2f}s @ {sr}Hz | RTF={t_gen/audio_s:.4f}x"
        )


if __name__ == "__main__":
    main()
