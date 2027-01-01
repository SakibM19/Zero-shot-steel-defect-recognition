# Zero-shot steel defect recognition with small local language models

Code, descriptions and results for the paper "Zero-Shot Visual Recognition of Steel Defects with Small Local
Language Models: A Feasibility Study".

A local LLM (run with Ollama) writes short appearance descriptions of each class. A text embedder turns them into
class anchors. A two-layer head on frozen MobileNetV3-Large features is trained on the 47 DTD texture classes and
tested zero-shot on steel defects (NEU, 6 classes; X-SDD, 7 classes). In short: results on NEU are above chance,
but this does not carry over to X-SDD.

## Requirements
- Python 3.12 with torch, torchvision, transformers, numpy, pillow, matplotlib, psutil
- Ollama with: nomic-embed-text, gemma3:1b, qwen3:1.7b, llama3.2:3b, gemma3:4b, qwen3:4b-instruct
- For the embedder test only: mxbai-embed-large, bge-m3, all-minilm
- CPU is enough; all reported numbers come from a laptop CPU

## Data (not included)
Download NEU (NEU-CLS, 1,800 images), X-SDD (1,360 images) and DTD (47 classes, 5,640 images) from their
authors' pages.

## Run order
    python step1_gen_descriptions.py --models gemma3:1b qwen3:1.7b llama3.2:3b gemma3:4b qwen3:4b-instruct --n 10
    python t1_gen_texture_descriptions.py --dtd DTD --models gemma3:1b qwen3:1.7b llama3.2:3b gemma3:4b qwen3:4b-instruct --n 6
    python step2_embed_text.py
    python t2_embed_texture_text.py --dtd DTD
    python step3_extract_features.py --data NEU
    python t3_extract_dtd_features.py --dtd DTD

    python new_tests.py --gens 5 --second XSDD
    python next_tests.py --neu NEU --second XSDD
    python extra_tests.py --parts embedder --neu NEU --second XSDD
    python extra_tests.py --parts backbone --neu NEU --second XSDD --dtd DTD
    python extra_tests.py --parts clip --neu NEU --second XSDD
    python ref_test.py --second XSDD

Replace NEU, XSDD and DTD with the folder paths.

## Scripts
| Script | What it gives in the paper |
|---|---|
| new_tests.py | Five-description-set results, X-SDD, labelled-image combinations, small unlabelled subsets |
| t4_run_texture_zsl.py | Main method and ablations |
| t5_controls.py | Shuffled-text controls |
| t9_leakage.py | Removal of related DTD classes (the removed classes are listed in the script) |
| t6_supervised_reference.py | Classifiers trained on labelled images |
| step5_bench_latency.py | Latency and model size |
| step6_clip_baseline.py | CLIP with a single prompt |
| next_tests.py | Sample images, CLIP with the LLM descriptions, follow-up text tests |
| extra_tests.py | Other text embedders and image models, CLIP prompt ensemble |
| ref_test.py | Descriptions written from reference images (X-SDD) |

anchor_diagnostics.py and t8_figures.py are analysis helpers. step4_run_zsl.py, step1b_attributes.py,
pairs_report.py and merge_embeds.py belong to an earlier, abandoned protocol and are not needed.

## Result files
- new_results/ : outputs of new_tests, next_tests, extra_tests and ref_test, including the generated descriptions
  of later runs
- descriptions/, texture_descriptions/ : first description set
- handdesc_xsdd.txt : descriptions drafted with Claude (Anthropic) for an earlier trial on X-SDD
- results.csv : output of the abandoned protocol
- Some scripts write a fixed file name, so a later run overwrites an earlier one.
