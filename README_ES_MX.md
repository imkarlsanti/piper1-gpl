# Piper Español Mexicano (Plug & Play)

Rama personalizada sobre `OHF-Voice/piper1-gpl` optimizada para español mexicano (`es_MX-claude-high`) en CPU sin modelos externos ni DSP artificial.

## Mejoras incluidas
- **Arco melódico continuo por oración:** mantiene comas, dos puntos y paréntesis dentro de una sola pasada de VITS para conservar su entonación natural y separa solo entre oraciones y párrafos.
- **Corrección IPA para español (`es-419`):** corrige hiatos `ía`/`ío` (`mecanografía`, `frío`), diéresis `güi`/`güe` (`pingüino`, `cigüeña`), suaviza `jj` y desacentúa palabras átonas en medio de frase.
- **Best-of-3 prosódico automático:** genera 3 tomas puras de VITS por oración y elige la de mejor curva natural de tono (F0) en ~2 ms.
- **Normalizador de español real:** fechas, horas, monedas (`$1,500 MXN`), porcentajes, unidades, abreviaturas, limpieza de Markdown y diccionario editable [`pronunciaciones.json`](pronunciaciones.json).
- **Tuning ONNX Runtime** para núcleos físicos + reproducción directa en vivo (`--play` con PipeWire/ALSA).

## Uso rápido
```bash
# 1. Instalar piper-tts en un entorno Python (aporta espeakbridge y onnxruntime)
pip install piper-tts

# 2. Correr speak_mx.py apuntando PYTHONPATH a src/ (descarga es_MX-claude-high automáticamente)
PYTHONPATH=src python speak_mx.py --play "Hola, esta es una prueba en español mexicano."
PYTHONPATH=src python speak_mx.py "Hola, esta es una prueba." -o salida.wav
```
