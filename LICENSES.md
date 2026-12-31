# Other people's work in this repository

This project is for personal, non-commercial use, because some of these parts require it.

| Part | From | License |
|---|---|---|
| `models/hey_jarvis.onnx`, `melspectrogram.onnx`, `embedding_model.onnx` | [openWakeWord](https://github.com/dscripka/openWakeWord) by David Scripka. The embedding model is from Google. | Models: CC BY-NC-SA 4.0. Code and embedding model: Apache 2.0 |
| `models/silero_vad.onnx` | [Silero VAD](https://github.com/snakers4/silero-vad) | MIT |
| `models/words.onnx.*`, `words-tokens.txt` | NVIDIA NeMo parakeet-tdt_ctc-110m, converted for [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and split into pieces | See NVIDIA's model card |
| `models/alan.onnx` | [Piper](https://github.com/OHF-Voice/piper1-gpl) voice en_GB-alan-medium, from the Mycroft AI `apope` recordings | See the voice's dataset page |
| `models/ryan.onnx` | Piper voice en_US-ryan-medium, from the RyanSpeech dataset | CC BY-NC-SA 4.0 |
| `lib/ort*` | [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) by Microsoft | MIT |
| `lib/piper_phonemize.*` | [piper-wasm](https://www.npmjs.com/package/@diffusionstudio/piper-wasm), which includes [espeak-ng](https://github.com/espeak-ng/espeak-ng) | espeak-ng: GPL 3.0 |

`lib/speech.js` is a JavaScript version of openWakeWord's streaming code and NeMo's audio processing.
