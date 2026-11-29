# Query router

The research graph classifies questions into factual, definition, comparison, aggregation, calculation, temporal, procedural, multi-hop, metadata, and out-of-scope intents. A configured adapter takes priority, then an LLM classification prompt, then the heuristic fallback. Comparison, aggregation, and multi-hop can trigger decomposition. Metadata uses BM25 and a document-metadata tool. Calculation can invoke the numeric tool.

## Reproduce training and scoring

```bash
python -m pip install -e '.[training]'
python scripts/train_router.py
python scripts/evaluate_router.py
```

The default small BERT encoder can run on CPU. For a CUDA LLM run:

```bash
python -m pip install -e '.[training,qlora]'
python scripts/train_router.py --model Qwen/Qwen2.5-0.5B --mode qlora
python scripts/evaluate_router.py
```

Automatic mode selects four-bit NF4 QLoRA when CUDA and bitsandbytes are present. Explicit `--mode qlora` also allows a CPU with a compatible bitsandbytes wheel. Use `--mode lora` to force standard LoRA, and optionally specify `--revision` to pin the base model. Set `ERDIC_ROUTER_ADAPTER_DIR=artifacts/router/adapter` to load the adapter at runtime. QLoRA adapters carry their quantization configuration so evaluation and serving reload the same 4-bit base. A focused smoke run can use `--train-limit 2 --max-steps 2 --output-dir artifacts/router-smoke`.

The local CPU QLoRA profile uses an instruction-tuned SmolLM2 decoder with a sequence-classification head:

```bash
python -m pip install -e '.[training,qlora]'
python scripts/train_router.py --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --mode qlora --epochs 1 \
  --output-dir artifacts/router-qlora
python scripts/evaluate_router.py --output-dir artifacts/router-qlora
```

The [generated data](../src/erdic/training/data/templates.json) contains 1,200 training examples and 240 each for validation and test. It partitions by template before expansion across shared topics. The [held-out set](../src/erdic/training/data/held_out.json) has 100 separate authored questions. Accuracy, macro F1, per-class F1, and a confusion matrix are computed separately for each test set. Run `python scripts/evaluate_router.py --heuristic-only` for a model-free baseline.

The trainer writes a manifest with split counts, dataset hash, hardware mode, base-model revision, package versions, hyperparameters, and parameter counts. The training and held-out checks write distinct metric files. MLflow is optional.

## Reproduced CPU LoRA run

The restored trainer completed three epochs on all 1,200 training examples with seed 42, rank 8, batch size 16, learning rate 0.001, and `google/bert_uncased_L-2_H-128_A-2` revision `30b0a37ccaaa32f332884b96992754e246e48c5f`. The run used PyTorch 2.10.0, Transformers 4.57.6, and PEFT 0.18.1. The replacement dataset SHA-256 was `37d02d4560e3c37db7dda87d3aee78cdb357f9890c6e26f5fe02303e43cb9a36`.

| Test set | Heuristic accuracy / macro F1 | LoRA accuracy / macro F1 |
|---|---:|---:|
| Generated, held-out templates (240) | 0.2000 / 0.1200 | 0.3375 / 0.3505 |
| Hand-authored (100) | 0.1100 / 0.0354 | 0.5600 / 0.5580 |

These scores are from the replacement evaluation. They measure routing on this fixture and use a CPU LoRA adapter. CUDA QLoRA remains unverified.

## Verified CPU QLoRA run

The SmolLM2 profile trained for one full epoch on 1,200 examples with seed 42, rank 8, batch size 16, and learning rate 0.001. It verified 210 NF4 layers on the frozen base and trained 2,448,000 adapter and classification-head parameters. The base used double quantization with bitsandbytes 0.50.2, PEFT 0.18.1, and Transformers 4.57.6. The evaluation reloaded the saved adapter with its NF4 configuration.

| Test set | Heuristic accuracy / macro F1 | SmolLM2 QLoRA accuracy / macro F1 |
|---|---:|---:|
| Generated, held-out templates (240) | 0.2000 / 0.1200 | 0.6417 / 0.6112 |
| Separately authored (100) | 0.1100 / 0.0354 | 0.5600 / 0.5395 |

These are scores on the same replacement splits as the CPU LoRA run above. QLoRA and LoRA tied on held-out accuracy and used different base models.

## Historical claims

The [original README](https://github.com/deepakbavge12321/ERDIC/blob/8d129070c99413739af6b700f7e01f970f2b7b15/README.md) reported adapter accuracy of 1.000 on a shared-template split, 0.48 accuracy and 0.4843 macro F1 on held-out questions, and a heuristic baseline of 0.27 accuracy and 0.2638 macro F1. The original training data, adapter, confusion matrix, and run records were absent. Scores from the replacement fixtures are a separate experiment.
