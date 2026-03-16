# bloom7b-lora-finetuning

Fine-tuning [bigscience/bloom-7b1](https://huggingface.co/bigscience/bloom-7b1) using **PEFT** and **LoRA** with 8-bit quantization to predict tags from English quotes.

Only ~0.1% of model parameters are trained — making this runnable on a single consumer GPU.

---

## What this does

Given a quote as input, the model learns to predict relevant tags for it.

```
"Not all those who wander are lost." ->: ['journey', 'inspirational', 'wisdom']
```

The base model (BLOOM-7B) is frozen. A small set of LoRA adapter weights are trained on top using the [Abirate/english_quotes](https://huggingface.co/datasets/Abirate/english_quotes) dataset.

---

## Techniques used

| Technique | Purpose |
|---|---|
| **LoRA** (Low-Rank Adaptation) | Trains small adapter matrices instead of the full model |
| **8-bit Quantization** | Loads the 7B model in ~7GB VRAM via `bitsandbytes` |
| **Gradient Checkpointing** | Reduces memory usage during backprop |
| **Mixed Precision (fp16)** | Speeds up training on modern GPUs |

---

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended: 16GB+ VRAM, e.g. A100, V100, RTX 3090)
- Hugging Face account (to push/pull adapters from the Hub)

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Clone the repo

```bash
git clone https://github.com/your-username/bloom7b-lora-finetuning.git
cd bloom7b-lora-finetuning
```

### 2. Authenticate with Hugging Face

```bash
huggingface-cli login
```

### 3. Update the Hub model ID

In `peft_finetune_bloom7b_tagger.py`, set `HUB_MODEL_ID` to your own Hub repo:

```python
HUB_MODEL_ID = "your-username/bloom-7b1-lora-tagger"
```

### 4. Run

```bash
python peft_finetune_bloom7b_tagger.py
```

This will:
1. Load and quantize BLOOM-7B
2. Freeze base weights and attach LoRA adapters
3. Train for 200 steps on the quotes dataset
4. Push the adapter weights to your Hugging Face Hub repo
5. Reload from Hub and run a sample inference

---

## LoRA Configuration

```python
LoraConfig(
    r=16,            # rank of the update matrices
    lora_alpha=32,   # scaling factor
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
```

Trainable parameters are roughly **0.1%** of total model parameters.

---

## Project structure

```
bloom7b-lora-finetuning/
├── peft_finetune_bloom7b_tagger.py   # main training + inference script
├── requirements.txt                  # dependencies
└── README.md
```

---

## References

- [PEFT library](https://github.com/huggingface/peft) — Hugging Face
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Hu et al., 2021
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes) — 8-bit optimizers and quantization
- [bigscience/bloom-7b1](https://huggingface.co/bigscience/bloom-7b1) — base model
- [Abirate/english_quotes](https://huggingface.co/datasets/Abirate/english_quotes) — training dataset

---

## License

MIT
