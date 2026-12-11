# Sävy models

Model files downloaded by the Sävy app (an Android app that estimates the emotional tone of your own
speech on the phone and can translate conversation text on the phone). Files are published as release assets and verified in the app with SHA-256.

## emotion2vec+ base, int8 (`emotion2vec-plus-base-int8-v1`)

| | |
|---|---|
| File | `emotion2vec_plus_base_int8.onnx` |
| Size | 117 847 319 bytes |
| SHA-256 | `a5218091698d418705998cbbfb8003120776c9efc06f72109e42b6890d1c8eb0` |
| Input | `input`: float32 `[batch, samples]`, 16 kHz mono audio in −1…1 (any length; the model normalises it) |
| Outputs | `probs`: float32 `[batch, 9]`, `embedding`: float32 `[batch, 768]` |
| Labels | angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown |

### Source and attribution

This is a derivative of **emotion2vec+ base** (`emotion2vec/emotion2vec_plus_base`) by Alibaba DAMO Academy,
released under the **FunASR Model Open Source License v1.1** (included as `LICENSE-FunASR-MODEL`).
Model name and source are retained as the license requires.

- Original model: https://huggingface.co/emotion2vec/emotion2vec_plus_base
- Paper: Ziyang Ma et al., *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation*,
  ACL 2024. https://arxiv.org/abs/2312.15185
- Code: https://github.com/ddlBoJack/emotion2vec

### How this file was made

1. Starting point: the ONNX export `pankotaro/emotion2vec-plus-base-onnx`
   (`emotion2vec_plus_base.onnx`, SHA-256 `a9ddcc2f4254c3da1dc2a51ea5e38df32e2a84724519e343499f05f0ea2b3506`). Its weights were checked against the official
   `model.pt` with `verify_weights.py`: all 93 171 212 parameters are identical, and the classifier head equals
   `model.proj`. The checkpoint is read without PyTorch and without executing pickle code.
2. `build_app_model.py`: the classifier head is embedded in the graph (mean over frames → linear → softmax),
   and the transformer MatMul weights are dynamically quantised to int8 (per channel). The convolutional
   feature extractor and the head stay float32.

### Accuracy check (acted speech, 6 classes: angry, disgusted, fearful, happy, neutral, sad)

| Dataset | Samples | float32 | int8 (this file) |
|---|---|---|---|
| CREMA-D (English), 20 actors | 118 | 83.9 % | 82.2 % |
| EmoDB (German) | 454 | 98.9 % | 98.9 % |

int8 and float32 agree on the top class for 99.4 % of the 653 clips. These figures are probably optimistic:
the datasets may be part of the model's training data, and everyday speech is harder than acted speech.
EmoDB's "boredom" clips were all classified as `other`. Other languages were not checked.

### Disclaimer

Provided as is, for reference and learning, as stated in the FunASR license. The model estimates expressed
emotion from the voice. It is not a diagnosis and not a lie detector.

## Opus-MT translation models, int8 (`opus-mt-int8-v1`)

On-device translation of conversation text in the Sävy app. One zip per direction, to and from English
(other pairs are translated via English). Each zip contains `encoder.onnx`, `decoder.onnx` (merged decoder with
KV cache), `source.spm`, `vocab.txt`, `model.txt`, `README.txt` and, for Apache-2.0 models, `LICENSE-Apache-2.0.txt`.

| File | Direction | Bytes | SHA-256 | Original model | ONNX int8 conversion | License |
|---|---|---|---|---|---|---|
| `opus-mt-fi-en-int8.zip` | fi → en | 108 306 636 | `a40a8783ce906205444417bef1a3ab95667375dac85325540f6c59c013d4f059` | Helsinki-NLP/opus-mt-fi-en | Xenova/opus-mt-fi-en | Apache-2.0 |
| `opus-mt-en-fi-int8.zip` | en → fi | 113 823 251 | `8bc1aa9a3baceb0c096ef057f409fb700b9bf346b09d24b8760f61ac66015e9c` | Helsinki-NLP/opus-mt-en-fi | Xenova/opus-mt-en-fi | Apache-2.0 |
| `opus-mt-fr-en-int8.zip` | fr → en | 108 128 361 | `43e73d6c340035ebe0edde1a6f242d3f4fa7af326cb8e881c9dcd3fade38ef79` | Helsinki-NLP/opus-mt-fr-en | Xenova/opus-mt-fr-en | Apache-2.0 |
| `opus-mt-en-fr-int8.zip` | en → fr | 108 120 781 | `9c949ec9d7ee4ea2b37b90b56e6883968e6866880a1492d7b3613e9362dd50e0` | Helsinki-NLP/opus-mt-en-fr | Xenova/opus-mt-en-fr | Apache-2.0 |
| `opus-mt-sv-en-int8.zip` | sv → en | 104 975 306 | `9a1fc885d2c569bead9b39189645779af5c1e32693ab854b60f6ccb98bbdcbb8` | Helsinki-NLP/opus-mt-sv-en | Xenova/opus-mt-sv-en | Apache-2.0 |
| `opus-mt-en-sv-int8.zip` | en → sv | 104 962 363 | `d4520c2a393fabcdb320904b58774528ed08684ab33a5ddde7c30ec107b55c3e` | Helsinki-NLP/opus-mt-en-sv | Xenova/opus-mt-en-sv | Apache-2.0 |
| `opus-mt-de-en-int8.zip` | de → en | 106 677 063 | `1f535363301e45631322e1679095ace1ffbc9cbdc1b376aefdae942d65154ba6` | Helsinki-NLP/opus-mt-de-en | Xenova/opus-mt-de-en | Apache-2.0 |
| `opus-mt-en-de-int8.zip` | en → de | 106 655 845 | `9c87e937912fd48c1dd6e621c937127d9c6becbf2a60fde4aa5ed4fb0c7d1300` | Helsinki-NLP/opus-mt-en-de | Xenova/opus-mt-en-de | CC-BY-4.0 |
| `opus-mt-es-en-int8.zip` | es → en | 113 821 764 | `49336e5a5f8ae292326a6299574a09dbcd87ab1bdee8810f3f4fb54fe15f2d97` | Helsinki-NLP/opus-mt-es-en | Xenova/opus-mt-es-en | Apache-2.0 |
| `opus-mt-en-es-int8.zip` | en → es | 113 818 135 | `4e426b0158a735fbfb786ec7758f096b5632fc562e1aead25ca37ef282a35b46` | Helsinki-NLP/opus-mt-en-es | Xenova/opus-mt-en-es | Apache-2.0 |
| `opus-mt-it-en-int8.zip` | it → en | 129 780 556 | `f5c50a19da235a29749d72a9996c86f9dc920e04dd83a1a8c4776a172e42cf24` | Helsinki-NLP/opus-mt-it-en | Xenova/opus-mt-it-en | Apache-2.0 |
| `opus-mt-en-it-int8.zip` | en → it | 129 423 489 | `595a04273996969b8dc28751bc42dea1f70926c88387ece21df4f852ea84f5ee` | Helsinki-NLP/opus-mt-en-it | Xenova/opus-mt-en-it | Apache-2.0 |
| `opus-mt-pt-en-int8.zip` | pt → en | 113 790 141 | `fe85edc28beed5b8e29310dfd272f42598cff399c3b0f980716c755de993df63` | Helsinki-NLP/opus-mt-ROMANCE-en | Xenova/opus-mt-ROMANCE-en | Apache-2.0 |
| `opus-mt-en-pt-int8.zip` | en → pt | 113 781 080 | `ec7702b82a501f7bf10dcacc9469f399e07cc086e857925d38f928d2c232a8ba` | Helsinki-NLP/opus-mt-en-ROMANCE | Xenova/opus-mt-en-ROMANCE | Apache-2.0 |
| `opus-mt-tr-en-int8.zip` | tr → en | 111 123 966 | `4fccdfab9f19fd20ebad4d1c051e3ef99bf3848c4e28f2f2c8851f2305111e89` | Helsinki-NLP/opus-mt-tr-en | Xenova/opus-mt-tr-en | Apache-2.0 |
| `opus-mt-en-tr-int8.zip` | en → tr | 236 650 064 | `db08621073334ad56c9739500ab793e2af469f2839d89e580e5298c45f7d6250` | Helsinki-NLP/opus-mt-en-trk | onnx-community/opus-mt-en-trk-ONNX | Apache-2.0 |
| `opus-mt-ar-en-int8.zip` | ar → en | 111 601 087 | `de6f90cd5ebb020020cc299f4191633e130de04876d60cbbad6c92e1997aa7e8` | Helsinki-NLP/opus-mt-ar-en | Xenova/opus-mt-ar-en | Apache-2.0 |
| `opus-mt-en-ar-int8.zip` | en → ar | 111 555 823 | `7be7b333d07039117c28f388ebdd8b41972a1acaa041d3c3c3dc97af5dc08dee` | Helsinki-NLP/opus-mt-en-ar | Xenova/opus-mt-en-ar | Apache-2.0 |

Multilingual target models need a language token, stored in `model.txt`: `>>pt<<` (en → pt; `>>pt_PT<<` produced
mixed Catalan/Spanish output), `>>tur<<` (en → tr), `>>ara<<` (en → ar). The en → tr conversion keeps its shared
embedding in float32, so it is about twice the size of the others.

### Source and attribution

Opus-MT models by the Language Technology Research Group at the University of Helsinki (Helsinki-NLP):
J. Tiedemann and S. Thottingal (2020), *OPUS-MT – Building open translation services for the World*, EAMT 2020.
https://github.com/Helsinki-NLP/Opus-MT. The ONNX/int8 files are the unmodified conversions published by
Xenova and onnx-community on Hugging Face (revision recorded in each `model.txt`); only `vocab.json` was rewritten
as `vocab.txt` (one piece per line, line number = id). Licenses follow the original models: Apache 2.0
(`opus-mt/LICENSE-Apache-2.0.txt`), English → German CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

### How the packages were made

`opus-mt/package.py` checks the vocabulary (contiguous ids, required special tokens, language token, decoder start
and end ids from `config.json`) and writes the zips deterministically. Each direction was checked in the app's
Kotlin translator (greedy decoding) with a test sentence; for example fi → en: "Olin todella iloinen nähdessäni
sinut, mutta olen vähän huolissani huomisesta." → "I was really happy to see you, but I'm a little worried about
tomorrow."

### Disclaimer

Machine translation is indicative and can be wrong; the app tells its users so.
