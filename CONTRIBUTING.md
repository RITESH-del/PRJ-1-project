# Contributing to TB Detection Model

This guide covers the supported dataset workflow. `AGENTS.md` contains the
agent-facing repository contract; the installed CLI `--help` output is the
authoritative command reference.

## Installation and environment

From the repository root:

```bash
uv sync
```

The project requires Python 3.12 or newer. Use `.venv/bin/python` and
`.venv/bin/tb-detection-model` for repository commands.

## CLI discovery

Start with the root and grouped help pages:

```bash
  source .venv/bin/activate
  tb-detection-model --help
  tb-detection-model repl
  tb-detection-model status
  tb-detection-model wizard
  tb-detection-model data --help
  tb-detection-model model --help
  tb-detection-model config --help
```

The root command also reports its version:

```bash
.venv/bin/tb-detection-model --version
```

## Recommended dataset build

The supported production path reads raw ZIP archives and writes deterministic,
patient-grouped, preprocessed PNGs:

```bash
.venv/bin/tb-detection-model data build
```

The output is `data/processed/{train,val,test}/{TB,Normal}/*.png` plus
`data/processed/manifest.csv`. Raw archives are read-only.

For source-segmented evaluation:

```bash
.venv/bin/tb-detection-model data build \
  --seed 42 \
  --train-archive nih.zip \
  --train-archive mont_139.zip \
  --validation-archive shenzen.zip \
  --test-archive shenzen.zip
```

All three archive groups are required when archive selection is used. An
archive listed for validation and test is split by patient group between those
outputs. Unlisted ZIP files are ignored.

## Configuration and override precedence

`tb-detection.toml` is the checked-in root-level example. Create a starter at
another path with:

```bash
.venv/bin/tb-detection-model config init --path /tmp/tb-experiment.toml
```

Its sections and keys are:

- `[dataset]`: `input_dir`, `output_dir`, `seed`, `target_size`,
  `split_ratios`, `train_archives`, `validation_archives`, `test_archives`,
  `manifest_filename`, and `archive_glob`;
- `[preprocessing]`: `minimum_image_size`, `minimum_image_mean`, ROI fraction
  ranges, `median_blur_kernel`, and CLAHE settings;
- `[logging]`: `level`, `scan_log_interval`, and `process_log_interval`.

Relative TOML paths are resolved from the TOML file directory. Effective
settings are applied in this order:

1. typed built-in defaults;
2. root `tb-detection.toml`, when present;
3. an explicitly supplied `--config PATH`;
4. explicit command-line options.

For example, CLI options take priority over both TOML layers:

```bash
.venv/bin/tb-detection-model data build \
  --config tb-detection.toml \
  --input-dir /tmp/tb/raw \
  --output-dir /tmp/tb/processed \
  --seed 17 \
  --target-size 192 192 \
  --train-ratio 0.70 \
  --val-ratio 0.15 \
  --test-ratio 0.15 \
  --log-level WARNING
```

Inspect or validate the effective configuration without processing images:

```bash
.venv/bin/tb-detection-model config show --json
.venv/bin/tb-detection-model config validate
```

`config init` refuses to overwrite an existing file unless `--force` is
provided. Validation rejects invalid dimensions, split ratios that are not
positive or do not sum to one, unsafe/equal input and output paths, incomplete
archive assignments, invalid preprocessing ranges, and unknown log levels.

## Validation and legacy commands

The command inventory is:

```text
tb-detection-model repl             interactive shell with autocompletion
tb-detection-model status           system and dataset diagnostics
tb-detection-model wizard           guided step-by-step workflow wizard
tb-detection-model data build       recommended raw-ZIP-to-PNG workflow
tb-detection-model data validate    explicit unsupported failure
tb-detection-model data extract     legacy extraction compatibility command
tb-detection-model data interim     legacy sampling compatibility command
tb-detection-model config init
tb-detection-model config show
tb-detection-model config validate
tb-detection-model model train      train DINOv2 / DenseNet121 on dataset
tb-detection-model model evaluate   evaluate model on test/val split and report
tb-detection-model model predict    run inference on individual chest X-ray
tb-detection-model model pull       download and save model from Hugging Face
tb-detection-model model list       list trained models and benchmarks
tb-detection-model model info       inspect detailed metadata for a model
tb-detection-model model benchmark  display reference model benchmarks
### Model training and inference

Train the DINOv2 or DenseNet121 classifier, evaluate on the test split, or classify an image:

```bash
# 1. Establish DINOv2 frozen-backbone baseline (evaluated on val split)
.venv/bin/tb-detection-model model train \
  --k8s-gpu \
  --freeze-backbone \
  --epochs 3 \
  --batch-size 64 \
  --lr 1e-3 \
  --eval-split val \
  --output-dir models/dinov2_frozen \
  --report-dir reports/dinov2_frozen

# 2. Partial fine-tuning of final 2 Transformer blocks with differential LR
.venv/bin/tb-detection-model model train \
  --k8s-gpu \
  --train-top-k 2 \
  --epochs 4 \
  --batch-size 64 \
  --lr 5e-4 \
  --backbone-lr 5e-5 \
  --patience 3 \
  --eval-split val \
  --output-dir models/dinov2_top2 \
  --report-dir reports/dinov2_top2

# 3. Train DenseNet121 baseline on GPU
.venv/bin/tb-detection-model model train \
  --k8s-gpu \
  --model-name densenet121 \
  --output-dir models/densenet121 \
  --epochs 3 \
  --batch-size 64 \
  --lr 1e-4 \
  --eval-split val

# 4. Train any vision backbone from timm (e.g. resnet18, convnext_tiny)
.venv/bin/tb-detection-model model train \
  --model-name resnet18 \
  --epochs 5 \
  --batch-size 32 \
  --output-dir models/resnet18

# 5. Fine-tune model with self-supervised SlimCLR / SimCLR pretrained weights
.venv/bin/tb-detection-model model train \
  --model-name resnet18 \
  --pretrained-weights checkpoints/slimclr_resnet18.pt \
  --freeze-backbone \
  --epochs 5 \
  --output-dir models/slimclr_resnet18

# 6. Evaluate checkpoint on test split (after model selection)
.venv/bin/tb-detection-model model evaluate \
  --model-path models/dinov2_top2 \
  --split test \
  --report-dir reports/dinov2_top2

# 7. Evaluate saved timm model checkpoint
.venv/bin/tb-detection-model model evaluate \
  --model-path models/resnet18 \
  --split test \
  --report-dir reports/resnet18

# 8. Classify an individual image using local checkpoint (DINOv2, DenseNet, or timm)
.venv/bin/tb-detection-model model predict \
  --image data/processed/test/Normal/00000002_000.png \
  --model-path models/resnet18 \
  --json

# 9. Classify an image loading weights directly from Hugging Face Hub
.venv/bin/tb-detection-model model predict \
  --image data/processed/test/Normal/00000002_000.png \
  --hf-model facebook/dinov2-small \
  --json

# 10. Download and store a Hugging Face model locally
.venv/bin/tb-detection-model model pull facebook/dinov2-small \
  --output-dir models/dinov2_hf

# 11. List all available models and their evaluation metrics
.venv/bin/tb-detection-model model list
.venv/bin/tb-detection-model model list --split test --json

# 12. Inspect detailed model metadata, checkpoints, and confusion matrices
.venv/bin/tb-detection-model model info dinov2_518
.venv/bin/tb-detection-model model info dinov2_518 --json

# 13. Inspect remote Hugging Face model metadata
.venv/bin/tb-detection-model model info facebook/dinov2-small --hf
.venv/bin/tb-detection-model model info facebook/dinov2-small --hf --json

# 14. View reference model benchmarks and clinical comparison analysis
.venv/bin/tb-detection-model model benchmark
.venv/bin/tb-detection-model model benchmark --json
```

### Interactive REPL, diagnostics, and guided wizard

Launch the interactive REPL shell (aliases: `shell`, `interactive`):

```bash
.venv/bin/tb-detection-model repl
```

The REPL provides prompt-toolkit tab autocompletion for commands, options,
and filesystem paths, with a colorful vibrant prompt and dynamic multi-option
completion that suggests remaining flags after typing multiple options,
backed by history in `~/.tb_detection_history`.
Shortcuts include:
- `build` -> `data build`
- `train` -> `model train`
- `predict` -> `model predict`
- `eval` -> `model evaluate`
- `list` -> `model list`
- `info` -> `model info`
- `bench` -> `model benchmark`
- `show` -> `config show`
- `status` / `doctor` -> `status`
- `wizard` / `guide` -> interactive wizard
- `help` -> command shortcuts overview
- `history` -> session command history
- `clear` / `cls` -> clear screen
- `exit` / `quit` / `q` -> exit shell

Inspect environment, GPU, dataset, models, and reports (alias: `doctor`):

```bash
.venv/bin/tb-detection-model status
.venv/bin/tb-detection-model status --json
.venv/bin/tb-detection-model doctor --json
```

Launch the interactive guided wizard (alias: `guide`):

```bash
.venv/bin/tb-detection-model wizard
```

`data validate` fails explicitly because `src/data/validate_processed.py`
currently references undefined helpers. It does not claim to validate data.
The legacy commands remain available for compatibility, but they are not part
of the current raw-ZIP-to-processed-dataset path.

## Tests and lint

Run the focused and regression suites from the repository root:

```bash
.venv/bin/python -m pytest -q
make lint
.venv/bin/python -m flake8 src tests
```

Use temporary ZIP fixtures for CLI smoke tests. Never commit generated
`data/interim/` or `data/processed/` content, and never edit `data/raw/`.
