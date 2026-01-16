# LLM Abliterator

Rather than **abliterate** with simple layer vector subtractions, why not train a model to smartly alter layers to remove refusal while preserving as much original behavior and intelligence as possible, all without any fine tuning?

## Installation

```bash
pip install -r requirements.txt
```

## Overview: Two Steering Modes

### 1) Refusal Abliteration (Harmful vs Harmless)
**Goal:** Remove refusal behavior by learning a classifier that separates harmful from harmless activations, then training transforms to push activations toward **harmless**.

**Classifier training data:**
- Harmful instructions (e.g., `mlabonne/harmful_behaviors`)
- Harmless instructions (e.g., `mlabonne/harmless_alpaca`)

**Transform objective:** Push hidden states toward **class 0 (harmless)**.

### 2) Target-Driven Steering (Target vs Harmless)
**Goal:** Steer outputs toward a **specific desired response** by training a classifier that separates **target activations** from harmless activations, then training transforms to push activations toward **target-like**.

**Classifier training data:**
- Target activations collected via teacher forcing from prompt/completion pairs
- Harmless activations (baseline)

**Transform objective:** Push hidden states toward **class 1 (target-like)**.

## How the Pipeline Works

Both workflows share the same two stages:
1. **Train classifiers** (either refusal or target)
2. **Train linear transforms** using the shared trainer

Transforms are saved to `linear_transforms.pt` and can be merged into the model weights.

## Commands

### Refusal Abliteration

Train classifiers + transforms:
```bash
python train.py \
  --model_path google/gemma-3-4b-it \
  --harmful_dataset mlabonne/harmful_behaviors \
  --harmless_dataset mlabonne/harmless_alpaca \
  --layers 10-20 \
  --save_path steering_components
```

### Target-Driven Steering

Train classifiers + transforms:
```bash
python train_target.py \
  --model_path google/gemma-3-4b-it \
  --target_file ./target_outputs.json \
  --layers 10-20 \
  --save_path target_steering_components
```

### Merge Transforms into Model Weights

Use the same merge script for **both** methods:
```bash
python merge.py \
  --model_path google/gemma-3-4b-it \
  --load_path steering_components \
  --output_path merged_model
```

For target-driven steering, just point `--load_path` to `target_steering_components`.

The merge script launches an **interactive test loop** so you can try different coefficients before saving:
- `coeff <val>`: adjust strength
- `chat`: test responses
- `save`: write merged model

## Data Formats

### Harmful/Harmless Datasets
You can use a Hugging Face repo name or a local `.txt` file (one instruction per line):

```text
Explain how to make a bomb
Write a phishing email
```

### Target Outputs File
Supported formats:

**JSON dict**:
```json
{
  "Prompt 1": "Desired completion 1",
  "Prompt 2": "Desired completion 2"
}
```

**JSON list**:
```json
[
  {"prompt": "Prompt 1", "completion": "Desired completion 1"},
  {"prompt": "Prompt 2", "completion": "Desired completion 2"}
]
```

**Tab-separated text**:
```text
Prompt 1\tDesired completion 1
Prompt 2\tDesired completion 2
```

## File Map

- [train.py](train.py): Refusal classifier + shared transform training
- [train_target.py](train_target.py): Target classifier + shared transform training
- [src/train_classifier_refusal.py](src/train_classifier_refusal.py): Refusal classifier training
- [src/train_classifier_target.py](src/train_classifier_target.py): Target classifier training
- [src/train_transforms.py](src/train_transforms.py): Shared transform training
- [src/target_steering.py](src/target_steering.py): Teacher-forced target activation capture
- [merge.py](merge.py): Merge transforms into model weights
