# Zero-shot defect tagging with local-LLM text anchors (NEU surface defects)

## Setup (Windows, Command Prompt)
```
pip install numpy torch torchvision pillow psutil transformers
ollama pull nomic-embed-text
```
Download NEU surface defect data (NEU-CLS, 1800 images, 6 classes x 300 or NEU-DET) and unzip it anywhere.
Filenames like `Cr_1.bmp`, `crazing_1.jpg` or class folders are detected automatically.

## Run order
```
python step1_gen_descriptions.py --models llama3.2:3b gemma3:4b qwen3:4b-instruct qwen3:1.7b --n 10
python step1_gen_descriptions.py --models llama3.2:3b --n 10 --no-name
python step2_embed_text.py
python step3_extract_features.py --data "C:\path\to\NEU"
python step4_run_zsl.py --tags classname template llama3.2_3b gemma3_4b qwen3_4b-instruct qwen3_1.7b llama3.2_3b_noname --seeds 3
python step5_bench_latency.py --arch large
python step6_clip_baseline.py --data "C:\path\to\NEU"
```
Tag names = model name with `:` replaced by `_` (check the `descriptions` folder).

## What each step gives the paper
| Step | Paper content |
|---|---|
| step4 | Main results table: ZSL / seen / unseen / H for class-name vs template vs LLM descriptions; LLM-size ablation; name-hidden ablation |
| step5 | Latency (ms) and model size (MB) |
| step6 | CLIP baseline (accuracy + size) |
| results.csv | Std over 15 held-out pairs x seeds; plots |

Notes: 2-way ZSL chance is 50%. The main headline number is ZSL accuracy (unseen candidates only).
Ablations worth a line each: `--lam 0` (no description-matching loss), `--arch small`.

## GZSL and `--gamma` (important)
With `--gamma 0` the head is biased toward seen classes, so GZSL unseen accuracy (and H) can be near 0.
This is the well-known seen-class bias, not a bug. `--gamma` subtracts a constant from seen-class scores.
Its useful range depends on your text-embedding cosine spread, so check a few values (e.g. 0, 0.1, 0.3, 0.5, 1.0).
To stay honest, pick ONE gamma and use it for every text source in the table. Do not tune it per method
on the held-out classes, and state in the paper that it is a fixed calibration constant.
If time is short, report ZSL accuracy as the main result and GZSL as a limitation.

Sanity check (synthetic data, see smoke test): informative text anchors give about 70% ZSL vs. about 48% for random anchors.
Your real numbers on NEU will differ.
