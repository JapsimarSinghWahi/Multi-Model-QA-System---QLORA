import json
import os
import logging
import numpy as np
import torch
from datasets import Dataset
from training.data_loader import load_training_data
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling
)
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
from torch.utils.tensorboard import SummaryWriter
import evaluate

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Better suited for fine-tuning and my system's limited VRAM.
DATA_PATH = "data/training_qna_sleep.json"


def format_instruction(prompt, response, citations=""):
    """Format prompt and response following source data format"""
    # Keep consistent with mixtral/llama3 format from source data
    formatted = f"<|user|>\n{prompt}</s>\n<|assistant|>\n{response}"
    if citations:
        formatted += f"\n\nSources:\n{citations}"
    formatted += "</s>"
    return formatted


def preprocess(examples, tokenizer, max_length=1024):
    """Preprocess training examples with citations"""
    formatted_text = [
        format_instruction(prompt, response, citations)
        for prompt, response, citations in zip(
            examples["prompt"],
            examples["response"],
            examples.get("citations", [""] * len(examples["prompt"]))  # handle missing key safely
        )
    ]

    # Tokenize with proper padding and truncation
    model_inputs = tokenizer(
        formatted_text,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors=None
    )

    # Mask pad tokens in labels with -100 for loss ignoring
    labels = []
    for input_ids in model_inputs["input_ids"]:
        labels.append([
            (token if token != tokenizer.pad_token_id else -100)
            for token in input_ids
        ])
    model_inputs["labels"] = labels

    return model_inputs


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    labels_fixed = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels_fixed, skip_special_tokens=True)

    rouge_metric = evaluate.load("rouge")
    bleu_metric = evaluate.load("bleu")

    # Compute ROUGE - works on strings
    rouge_result = rouge_metric.compute(predictions=decoded_preds, references=decoded_labels)

    # Compute BLEU - pass raw strings, references as list of refs per prediction
    references = [[ref] for ref in decoded_labels]  # BLEU expects list of lists

    bleu_result = bleu_metric.compute(predictions=decoded_preds, references=references)

    return {
        "bleu": bleu_result["bleu"],
        "rouge1": rouge_result["rouge1"],
        "rouge2": rouge_result["rouge2"],
        "rougeL": rouge_result["rougeL"]
    }


def main():
    logger.info("Initializing fine-tuning with QLoRA...")

    writer = SummaryWriter(log_dir="runs/sleep_model")

    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        padding_side="right"
    )
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )
    )

    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    model = get_peft_model(model, peft_config)

    logger.info("Loading and preprocessing data...")

    # Assuming load_training_data returns tuple (train_dataset, eval_dataset)
    train_dataset, eval_dataset = load_training_data(DATA_PATH)


    train_tokenized = train_dataset.map(
        lambda x: preprocess(x, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names
    )
    eval_tokenized = eval_dataset.map(
        lambda x: preprocess(x, tokenizer),
        batched=True,
        remove_columns=eval_dataset.column_names
    )

    training_args = TrainingArguments(
        output_dir="models/sleep_model",
        per_device_train_batch_size=2,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=8,
        num_train_epochs=5,
        learning_rate=1e-4,  # Reduced learning rate for stability
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,  # increased eval steps to reduce freq noise
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",  # Use BLEU as main metric
        greater_is_better=True,
        fp16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
        remove_unused_columns=False,
        report_to=["tensorboard"],
        logging_dir="runs/sleep_model"
    )

    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=3,
        early_stopping_threshold=0.01
    )

    logger.info(f"Model parameters: {model.num_parameters():,}")
    logger.info(f"Training examples: {len(train_tokenized)}")
    logger.info(f"Validation examples: {len(eval_tokenized)}")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=eval_tokenized,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
            pad_to_multiple_of=8
        ),
        compute_metrics=compute_metrics,
        callbacks=[early_stopping]
    )

    logger.info("Starting training...")
    train_result = trainer.train()

    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    logger.info("Running final evaluation...")
    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)

    logger.info("Saving model...")
    trainer.save_model("models/sleep_model_final")
    tokenizer.save_pretrained("models/sleep_model_final")

    logger.info("Training completed successfully!")
    logger.info(f"Final training metrics: {metrics}")
    logger.info(f"Final evaluation metrics: {eval_metrics}")

    writer.close()


if __name__ == "__main__":
    main()
