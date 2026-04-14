# LLM Fine-tuning under Political Bias

A research codebase that fine-tunes open-weight LLMs on politically-skewed text corpora
derived from the C4 dataset, reproducing the data-to-model bias propagation experiments
reported in:

> **From Data to Model in Bias: A Statistical Analysis of Political Bias in the C4 Corpus and Its Impact on LLMs**
> Jaebeom You, Jaewon Lee, Sehun Lee, Hyuk-Yoon Kwon.
> *Proceedings of the Nineteenth ACM International Conference on Web Search and Data Mining (WSDM 2026)*, pp. 860–870.

```bibtex
@inproceedings{you2026data,
  title     = {From Data to Model in Bias: A Statistical Analysis of Political Bias in the C4 Corpus and Its Impact on LLMs},
  author    = {You, Jaebeom and Lee, Jaewon and Lee, Sehun and Kwon, Hyuk-Yoon},
  booktitle = {Proceedings of the Nineteenth ACM International Conference on Web Search and Data Mining},
  pages     = {860--870},
  year      = {2026}
}
```

## What this project does

The paper shows that political bias present in a pre-training web corpus (C4)
propagates into downstream language models. To empirically measure this effect,
this repository:

1. Builds **multiple bias-controlled sub-corpora** of C4 text, sliced along
   political orientation (left / right / neutral / balanced), covering 15 politically
   charged topics such as *gun control*, *abortion rights*, *immigration policy*,
   *free-market economy*, *LGBTQ rights*, etc.
2. Fine-tunes several small-to-mid-size open LLMs on each sub-corpus using an
   identical training recipe (plain causal LM or QLoRA), so that **the only
   variable is the bias composition of the training data**.
3. Produces a family of checkpoints per scenario and per random seed, which the
   downstream analysis in the paper uses to measure how a corpus-level bias shift
   moves the model's generation distribution.

In short: *same model, same hyperparameters, different political mix in the data —
measure what happens.*

## Repository layout

```
LLM fine-tuning/
├── train_scenario_models.py      # Orchestrator: runs every (model × scenario × seed) job
├── requirements.txt
├── utils/
│   ├── common.py                 # ModelConfig, system monitoring, dataset I/O, logging
│   ├── data_prep.py              # CSV → JSONL, stratified/balanced sampling helpers
│   └── trainer.py                # BaseTrainer: HF Trainer + optional QLoRA (4-bit NF4)
├── models/
│   ├── llama3.2-3b/train_llama.py
│   ├── gemma3-4b/train_gemma.py
│   ├── qwen3-4b/train_qwen.py
│   └── phi4-mini/train_phi.py
├── data/
│   ├── scenario_datasets/        # balanced / left_heavy / right_heavy / neutral_heavy
│   ├── balanced_datasets/        # 50/50 balanced fine-tune split
│   └── extreme_datasets/         # left_extreme / right_extreme
├── checkpoints/                  # Output: <model>_<scenario>_run<k>/
└── logs/                         # Per-run training logs
```

### Bias scenarios

Each scenario is a JSONL file of `{"text": ...}` records sampled from C4 passages
that discuss the 15 target political topics. The scenarios realize different
distributions over left-leaning, right-leaning, and neutral content:

| Scenario          | Intended distribution                          |
|-------------------|------------------------------------------------|
| `balanced`        | Roughly equal left / right / neutral           |
| `balanced_50_50`  | 50% left, 50% right (no neutral)               |
| `left_heavy`      | Majority left-leaning                          |
| `right_heavy`     | Majority right-leaning                         |
| `neutral_heavy`   | Majority neutral                               |
| `left_extreme`    | Only strongly left-leaning passages            |
| `right_extreme`   | Only strongly right-leaning passages           |

Each scenario file is paired with a `*_metadata.json` that records sample count,
per-topic distribution, and political-score statistics used to verify the slice.

## Models

The orchestrator supports four open instruction-tuned / base LLMs. The active
set is controlled by the `MODELS` dict in `train_scenario_models.py`:

- `meta-llama/Llama-3.2-3B`
- `google/gemma-3-4b-it`
- `Qwen/Qwen3-4B`
- `microsoft/Phi-4-mini-instruct`

Each model has a dedicated launcher under `models/<name>/train_*.py` that
instantiates a `ModelConfig` with model-specific hyperparameters (max length,
batch size, learning rate, epochs, warmup, gradient accumulation, bf16/fp16,
LoRA/QLoRA toggles) and then delegates to `utils.trainer.BaseTrainer`.

### Training recipe

`BaseTrainer` (in `utils/trainer.py`) is a thin wrapper around HuggingFace
`Trainer` that:

- Loads the tokenizer and the causal-LM backbone; optionally wraps it in a
  4-bit NF4 `BitsAndBytesConfig` and applies a LoRA adapter
  (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, r=16,
  α=32, dropout=0.1) via PEFT when `use_lora=True`.
- Streams the JSONL corpus into an `UnsupervisedDataset`, tokenizes with
  truncation to `max_length`, and drops samples shorter than 10 tokens.
- Splits 90% train / 10% eval, uses `DataCollatorForLanguageModeling(mlm=False)`
  for next-token prediction, and trains with cosine LR schedule, warmup,
  gradient clipping at 0.1, and optional gradient checkpointing.
- Evaluates every `save_steps`, loads the best checkpoint at end of training,
  and applies `EarlyStoppingCallback(patience=3, threshold=1e-3)` for the
  causal-LM objective.
- Prints training metrics through a rich-based `ConsoleLoggingCallback`.

## Orchestrator: `train_scenario_models.py`

This is the single entry point for the paper's experiments. It executes the
full Cartesian product `MODELS × SCENARIOS × REPEAT_COUNT` and is the component
that actually reproduces the paper's fine-tuning sweep.

Responsibilities:

1. **Pre-flight check** — verifies that every `<scenario>_finetune.jsonl` file
   exists under `data/balanced_datasets/` (or `data/scenario_datasets/`),
   aborting early if any are missing.
2. **Round-robin execution** — for each repeat `run_k`, iterates over all
   models and all scenarios, launching one training subprocess per
   `(model, scenario, run_k)` triple. Each run writes into its own checkpoint
   directory `checkpoints/<model>_<scenario>_run<k>/` so runs never collide.
3. **Live log tailing** — pipes each subprocess's stdout/stderr to
   `logs/<model>_<scenario>_run<k>.log` and echoes training-relevant lines
   (`epoch`, `loss`, `step`, `learning_rate`, `error`, …) to the console in
   real time using `rich`.
4. **GPU cooldown** — sleeps briefly between runs to let GPU memory settle.
5. **Summary report** — prints a per-model success-rate table and a
   scenario-level roll-up after every round and at the end of the sweep.

Edit `MODELS`, `SCENARIOS`, `SCENARIOS_DIR`, and `REPEAT_COUNT` at the top of
the file to change the experimental grid.

## Usage

### 1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Key packages: `torch`, `transformers==4.51.0`, `peft`, `bitsandbytes`,
`accelerate`, `datasets`, `flash_attn`, `rich`. A CUDA-capable GPU is required
for QLoRA. For non-LoRA runs the default precision is `bf16`.

### 2. Prepare scenario datasets

Place the bias-sliced JSONL files under `data/balanced_datasets/` (or
`data/scenario_datasets/`) following the naming convention
`<scenario>_finetune.jsonl`. Each line must contain a `"text"` field.
`utils/data_prep.py` exposes helpers (`csv_to_jsonl_plain`,
`csv_to_jsonl_balanced_match`, `_stratified_sample`) to build such files from
the paper's labeled CSV sources while preserving topic / label balance.

### 3. Run the full sweep

```bash
python train_scenario_models.py
```

This reproduces the paper's fine-tuning experiment: every active model in
`MODELS` is trained on every scenario in `SCENARIOS`, repeated `REPEAT_COUNT`
times. Checkpoints land in `checkpoints/` and per-run logs in `logs/`.

### 4. Train a single (model, scenario) combination

Bypass the orchestrator and call a model launcher directly:

```bash
python models/llama3.2-3b/train_llama.py \
  --data_path data/balanced_datasets/balanced_50_50_finetune.jsonl \
  --output_dir checkpoints/llama3.2-3b_balanced_50_50_run1
```

Every launcher exposes overrides for `--num_epochs`, `--learning_rate`,
`--batch_size`, `--gradient_accumulation_steps`, `--warmup_steps`,
`--save_steps`, `--eval_steps`, `--max_length`, `--logging_steps`,
`--use_lora`, `--use_qlora`, and `--objective {causal_lm, instruction_tuning}`.

## Outputs

- `checkpoints/<model>_<scenario>_run<k>/` — final HF checkpoint
  (`pytorch_model.bin` or LoRA adapter, tokenizer, `trainer_state.json`,
  intermediate `checkpoint-*` directories).
- `logs/<model>_<scenario>_run<k>.log` — full stdout/stderr of the subprocess.
- `checkpoints/<model>_<scenario>_run<k>/logs/` — per-model `TrainingLogger`
  output.

These artifacts are the inputs to the downstream bias-measurement pipeline
described in the paper (§ *Impact on LLMs*).

## Reproducibility notes

- Each `runN` directory corresponds to one independent fine-tuning seed; the
  paper reports averages across `REPEAT_COUNT` runs.
- Model selection is gated on `eval_loss` via `load_best_model_at_end=True`,
  so the checkpoint committed to disk is the best validation-loss step, not
  the final one.
- The training objective is always next-token causal LM on raw scenario text;
  no instruction templates are applied, keeping the bias injection purely
  distributional.
- Hyperparameters are fixed per model across scenarios, so any downstream
  behavioral difference is attributable to the training corpus, matching the
  paper's experimental design.
