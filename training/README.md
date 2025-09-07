# Domain-Specific QA Model Training

This directory contains the training implementation for domain-specific QA models using TinyLlama with QLoRA fine-tuning. The approach is designed to create efficient, specialized models for different domains (car and sleep) while maintaining high performance and resource efficiency.

## Architecture Decisions

### Base Model Selection: TinyLlama-1.1B-Chat

TinyLlama was chosen as the base model for several key reasons:
1. **Resource Efficiency**: At 1.1B parameters, it provides a good balance between model capacity and computational requirements
2. **Chat-tuned**: Pre-trained on conversation data, making it well-suited for QA tasks
3. **Open Source**: Freely available and modifiable, ensuring reproducibility and customization
4. **Performance**: Despite its smaller size, it achieves good performance on chat and QA tasks

### Fine-tuning Approach: QLoRA (Quantized Low-Rank Adaptation)

QLoRA was selected as the fine-tuning method because:
1. **Memory Efficiency**: 4-bit quantization dramatically reduces memory requirements
2. **Training Stability**: LoRA's low-rank adaptation provides stable fine-tuning
3. **Quality Preservation**: Maintains model quality while enabling fine-tuning on consumer hardware
4. **Rapid Adaptation**: Allows quick domain adaptation with minimal resources

### Implementation Details

```python
quantization_config=BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False,
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)
```

## Training Configuration

### Hyperparameters

The training configuration was carefully tuned for optimal performance:

- **Batch Size**: Small batch size (2) with gradient accumulation (8 steps) for stable training
- **Learning Rate**: 1e-4 with cosine scheduling and 10% warmup for convergence
- **Training Duration**: 5 epochs with early stopping (patience=3) to prevent overfitting
- **Evaluation**: Regular evaluation every 100 steps using BLEU and ROUGE metrics
- **Checkpointing**: Saves best models based on BLEU score

### Data Processing

The training pipeline includes robust data handling:
- Consistent formatting of QA pairs with optional citations
- Proper tokenization with padding and truncation
- Label masking for efficient loss computation
- Dynamic handling of missing fields

## Evaluation Metrics

Multiple metrics are tracked for comprehensive evaluation:
1. **BLEU Score**: Primary metric for model selection
2. **ROUGE Scores**: Additional metrics for generation quality
   - ROUGE-1: Unigram overlap
   - ROUGE-2: Bigram overlap
   - ROUGE-L: Longest common subsequence

## TensorBoard Integration

Training progress is monitored through TensorBoard:
- Loss tracking
- Learning rate scheduling
- Metric evolution
- Model gradients and parameters

## Why This Approach Works

1. **Domain Specialization**
   - Separate models for car and sleep domains ensure focused expertise
   - QLoRA enables efficient adaptation while preserving base model knowledge
   - Small model size allows rapid inference in production

2. **Resource Efficiency**
   - 4-bit quantization reduces memory usage by ~4x
   - LoRA reduces trainable parameters to ~0.1% of full model
   - Enables training on consumer GPUs

3. **Quality Control**
   - Multiple evaluation metrics ensure robust model selection
   - Early stopping prevents overfitting
   - Regular evaluation tracks training progress

4. **Production Readiness**
   - Models can be easily exported and quantized
   - Lightweight enough for deployment
   - Consistent format handling for reliable inference

## Usage

```python
# Training a domain-specific model
python -m training.train_car_llm  # For car domain
python -m training.train_sleep_llm  # For sleep domain

# Monitor training
tensorboard --logdir runs/
```

## Directory Structure

```
training/
├── train_car_llm.py    # Car domain training script
├── train_sleep_llm.py  # Sleep domain training script
├── data_loader.py      # Data loading utilities
└── README.md          # This documentation
```

## Future Improvements

1. **Data Augmentation**: Implement techniques to expand training data
2. **Model Distillation**: Further compress models for faster inference
3. **Metric Enhancement**: Add domain-specific evaluation metrics
4. **Hyperparameter Optimization**: Automated tuning of training parameters
5. **Multi-Domain Training**: Explore efficient multi-domain adaptation