# Sävy models

Model files downloaded by the Sävy app (an Android app that estimates the emotional tone of your own
speech on the phone). Files are published as release assets and verified in the app with SHA-256.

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
