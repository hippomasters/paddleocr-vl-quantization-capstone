# PaddleOCR-VL-1.6 GPTQ quantization

[![tests](https://github.com/hippomasters/paddleocr-vl-quantization-capstone/actions/workflows/tests.yml/badge.svg)](https://github.com/hippomasters/paddleocr-vl-quantization-capstone/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![W8A16 model](https://img.shields.io/badge/%F0%9F%A4%97%20model-W8A16-yellow)](https://huggingface.co/adityatrha/PaddleOCR-VL-1.6-GPTQ-W8A16-G128)
[![W4A16 model](https://img.shields.io/badge/%F0%9F%A4%97%20model-W4A16-yellow)](https://huggingface.co/adityatrha/PaddleOCR-VL-1.6-GPTQ-W4A16-G128)

8-bit and 4-bit weight-only GPTQ versions of the PaddleOCR-VL-1.6 document-parsing model, with the code and evidence for a full OmniDocBench v1.6 benchmark against the original BF16 model.

B.Tech AI & ML capstone, NMIMS MPSTME Shirpur. Team: Aditya Gadwal and Deva Nithin Sai. Mentor: Prof. Mayank Kothari.

<p align="center"><img src="docs/images/results.svg" width="900" alt="On all 1,651 OmniDocBench v1.6 pages, the 8-bit GPTQ model scored 96.34 against 96.38 for the original, with a 20% smaller weights file. The 4-bit model scored 93.74 with a 31% smaller file."></p>

## Results

All 1,651 OmniDocBench v1.6 pages per model, scored with the official evaluator (pinned Docker image). Scores are 0–100; higher is better.

| Model | Weights file | Overall | Text | Tables | Formulas | Reading order |
|---|---|---|---|---|---|---|
| BF16 (original) | 1.92 GB | 96.38 | 96.83 | 94.84 | 97.45 | 87.29 |
| GPTQ W8A16 | 1.53 GB | 96.34 | 96.75 | 94.86 | 97.42 | 87.23 |
| GPTQ W4A16 | 1.33 GB | 93.74 | 96.03 | 91.54 | 93.65 | 86.97 |

Mean time per page, one region request at a time:

| Model | Seconds per page | Pages per hour | Relative to BF16 |
|---|---|---|---|
| BF16 | 6.39 | 563 | 1.00× |
| GPTQ W8A16 | 5.58 | 645 | 1.11× |
| GPTQ W4A16 | 5.34 | 674 | 1.16× |

The speed runs were made on different machines, so the speed column is not a controlled comparison. Source files: [`evidence/official_scores/`](evidence/official_scores/) and [`evidence/performance_recomputed.json`](evidence/performance_recomputed.json).

## How it works

1. **Layout:** PP-DocLayoutV3 finds the regions on the page (text, tables, formulas).
2. **Recognition:** each region crop goes to PaddleOCR-VL-1.6, served with vLLM. Only this model is quantized.
3. **Output:** the regions are joined into Markdown and a structured JSON file.

Quantization: GPTQ, weights only (activations stay 16-bit), group size 128, 234 weight matrices, calibrated on 512 DocLayNet pages that are not in the test set. In the laptop demo runs, vLLM selected Marlin kernels for the quantized weights.

## Use the models

The quantized models are on Hugging Face: [W8A16](https://huggingface.co/adityatrha/PaddleOCR-VL-1.6-GPTQ-W8A16-G128) and [W4A16](https://huggingface.co/adityatrha/PaddleOCR-VL-1.6-GPTQ-W4A16-G128). To parse a page image:

```sh
# 1. Check every downloaded model file, including its Python code
python scripts/verify_checkpoints.py --manifest config/checkpoint_hashes.json --variant W8A16 --checkpoint MODEL_DIR

# 2. Serve the model (vLLM environment)
python scripts/serve_model.py --model MODEL_DIR --served-model-name GPTQ_W8A16_G128 --variant W8A16 --port 8000

# 3. Parse a page (PaddleOCR environment)
python scripts/parse_page.py --image PAGE.png --layout-dir LAYOUT_DIR \
  --server-url http://127.0.0.1:8000/v1 --served-model-name GPTQ_W8A16_G128 --output-dir OUT_DIR
```

Use separate Python 3.12 environments for vLLM and PaddleOCR. Pinned versions: [`config/environment_versions.json`](config/environment_versions.json). Full steps, the original four-L4 set-up and how to repeat the benchmark: [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

## Local demo

<p align="center"><img src="evidence/presentation_demo_20261030/final-frame-captioned.png" width="820" alt="Local demo UI comparing BF16, W8A16 and W4A16 on one synthetic page"></p>

A browser UI on `127.0.0.1` runs the selected models one after another on one GPU and shows each model's output and time. The screenshot is from an RTX 4070 Laptop GPU on one synthetic page; it is not a benchmark. Video: [48-second run](evidence/presentation_demo_20261030/presentation-demo-short.mp4). Set-up: [demo/README_DEMO.md](demo/README_DEMO.md).

## Run the tests

No GPU is needed. The demo tests need Poppler (`pdfinfo`).

```sh
PYTHONPATH=scripts python -m unittest discover -s tests       # 29 tests
cd demo && PYTHONPATH=. python -m unittest discover -s tests  # 56 tests
```

<details>
<summary>Repository structure</summary>

| Path | Contents |
|---|---|
| `scripts/` | Checkpoint check, model server, page parser, benchmark driver, evaluator, performance summary |
| `tests/` | Unit tests for `scripts/` |
| `notebooks/` | The three Kaggle notebooks of the study: build bundle, quantize, full benchmark (source only) |
| `config/` | File hashes, environment versions and pinned source revisions |
| `evidence/` | Official scores, recomputed performance, smoke tests, demo runs, release records |
| `demo/` | Local browser demo and its tests |
| `docs/` | Reproduction guide and the script for the results figure |
| `models/` | Links to the model releases |

</details>

## Evidence and limits

- What was checked, and how: [evidence/VALIDATION.md](evidence/VALIDATION.md).
- The study ran on four NVIDIA L4 GPUs (one for vLLM, one for layout). Results on other hardware are not a replication.
- Not included: the model weights (on Hugging Face), the benchmark and calibration images, and offline package bundles. Get them from their sources under their own terms.

## License

Code and notebooks: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). The upstream PaddleOCR-VL-1.6 model and the GPTQ releases are also Apache-2.0, with their own attribution. The license does not cover third-party datasets or tools.
