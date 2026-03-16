"""
PEFT LoRA Fine-tuning of BLOOM-7B for Quote Tagging
=====================================================
Fine-tunes bigscience/bloom-7b1 using PEFT + LoRA + 8-bit quantization
on the Abirate/english_quotes dataset to predict tags from quotes.

Requirements:
    pip install bitsandbytes datasets accelerate loralib
    pip install git+https://github.com/huggingface/transformers.git@main
    pip install git+https://github.com/huggingface/peft.git
"""

import os
import torch
import torch.nn as nn
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel, PeftConfig
from datasets import load_dataset
from huggingface_hub import login


# ── Config ────────────────────────────────────────────────────────────────────

BASE_MODEL      = "bigscience/bloom-7b1"
HUB_MODEL_ID    = "samwit/bloom-7b1-lora-tagger"  # change to your Hub repo
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


# ── Helpers ───────────────────────────────────────────────────────────────────

def print_trainable_parameters(model):
    """Prints the number of trainable vs. total parameters in the model."""
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params       = sum(p.numel() for p in model.parameters())
    print(
        f"trainable params: {trainable_params:,} || "
        f"all params: {all_params:,} || "
        f"trainable%: {100 * trainable_params / all_params:.4f}%"
    )


class CastOutputToFloat(nn.Sequential):
    """Casts LM head output to float32 to stabilise mixed-precision training."""
    def forward(self, x):
        return super().forward(x).to(torch.float32)


# ── Model & Tokenizer ─────────────────────────────────────────────────────────

def load_base_model():
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        load_in_8bit=True,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    return model, tokenizer


def prepare_model_for_training(model):
    """Freeze base weights, enable gradient checkpointing, wrap LM head."""
    for param in model.parameters():
        param.requires_grad = False
        if param.ndim == 1:
            param.data = param.data.to(torch.float32)

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.lm_head = CastOutputToFloat(model.lm_head)
    return model


def apply_lora(model):
    """Wrap model with LoRA adapters via PEFT."""
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    print_trainable_parameters(model)
    return model


# ── Data ──────────────────────────────────────────────────────────────────────

def load_and_prepare_data(tokenizer):
    data = load_dataset("Abirate/english_quotes")

    def merge_columns(example):
        example["prediction"] = example["quote"] + " ->: " + str(example["tags"])
        return example

    data["train"] = data["train"].map(merge_columns)
    data = data.map(lambda samples: tokenizer(samples["prediction"]), batched=True)
    return data


# ── Training ──────────────────────────────────────────────────────────────────

def train(model, tokenizer, data):
    training_args = transformers.TrainingArguments(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=100,
        max_steps=200,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=1,
        output_dir="outputs",
    )

    trainer = transformers.Trainer(
        model=model,
        train_dataset=data["train"],
        args=training_args,
        data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    model.config.use_cache = False  # disable KV-cache during training
    trainer.train()
    return model


# ── Hub Push & Load ───────────────────────────────────────────────────────────

def push_to_hub(model):
    model.push_to_hub(
        HUB_MODEL_ID,
        use_auth_token=True,
        commit_message="basic training",
        private=True,
    )


def load_from_hub():
    config    = PeftConfig.from_pretrained(HUB_MODEL_ID)
    model     = AutoModelForCausalLM.from_pretrained(
                    config.base_model_name_or_path,
                    return_dict=True,
                    load_in_8bit=True,
                    device_map="auto",
                )
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path)
    model     = PeftModel.from_pretrained(model, HUB_MODEL_ID)
    return model, tokenizer


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(model, tokenizer, prompt: str):
    batch = tokenizer(prompt, return_tensors="pt")
    with torch.cuda.amp.autocast():
        output_tokens = model.generate(**batch, max_new_tokens=50)
    print(tokenizer.decode(output_tokens[0], skip_special_tokens=True))


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    login()  # authenticate with Hugging Face Hub

    # Fine-tune
    model, tokenizer = load_base_model()
    model            = prepare_model_for_training(model)
    model            = apply_lora(model)
    data             = load_and_prepare_data(tokenizer)
    model            = train(model, tokenizer, data)
    push_to_hub(model)

    # Reload from Hub and run inference
    model, tokenizer = load_from_hub()
    run_inference(
        model,
        tokenizer,
        prompt="\u201cTraining models with PEFT and LoRA is cool\u201d ->: ",
    )
