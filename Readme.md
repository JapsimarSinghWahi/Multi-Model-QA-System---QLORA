# Multi-Model QA System with Domain-Specific LLMs

## Overview

This system implements a specialized question-answering solution using:
- Two domain-specific LLMs fine-tuned with QLoRA on TinyLlama-1.1B-Chat:
  - Car domain expert for automotive-related queries
  - Sleep science expert for sleep-related questions
- Intelligent query router using semantic similarity matching with sentence transformers
- Memory-efficient inference pipeline with 4-bit quantization
- Comprehensive training and evaluation pipeline

## Features

- **QLoRA Fine-tuning**: Memory-efficient training using 4-bit quantization
- **Domain Specialization**: Models trained on curated domain-specific datasets
- **Smart Query Routing**: Automatic classification of queries to appropriate model
- **Optimized Inference**: 4-bit quantized models with performance monitoring
- **Evaluation Framework**: Comprehensive metrics including:
  - Response accuracy (BLEU, ROUGE scores)
  - Inference latency tracking
  - Memory usage analysis
  - Router accuracy metrics

## Setup

1. **Environment Setup:**
    ```bash
    # Create and activate virtual environment (recommended)
    python -m venv venv
    source venv/bin/activate  # Linux/Mac

    # Install dependencies
    pip install -r requirements.txt
    ```

2. **Data Preparation:**
    - Datasets in `data/` folder:
      - `training_qna_car.json`
      - `training_qna_sleep.json`
    - Format:
      ```json
      {
        "prompt": "user question here",
        "response": "detailed answer here",
        "summaries": "optional summaries"
      }
      ```

3. **Training:**
    ```bash
    # Train car domain model (Run from My_qna folder)
    python -m training.train_car_llm

    # Train sleep domain model
    python -m training.train_sleep_llm
    ```
    Models are saved in `models/car_model_final/` and `models/sleep_model_final/`

4. **Evaluate Inference Pipeline with some examples:**
    ```bash
    python -m inference.evaluate_inference_pipeline
    ```
    The system will automatically:
    - Classify the query domain
    - Route to appropriate model
    - Generate a contextual response
    - Test some cases with metrics

5. **Ask the Expert**
    ```bash
    python -m inference.ask_expert
    ```
    This handles - 
    -  Query preprocessing, 
    - Routing, 
    - Model inference, and
    - Response formatting
    - `--show-metrics` shows the metrics with each response.
    - `quit/exit` to exit. 

## Technical Details

### Model Architecture
- Base Model: TinyLlama-1.1B-Chat
- Fine-tuning: QLoRA (Quantized Low-Rank Adaptation)
- Quantization: 4-bit (NF4 format)
- Training Features:
  - Gradient checkpointing
  - Mixed precision (fp16)
  - Early stopping
  - Learning rate scheduling

### Query Router
- Semantic similarity matching using sentence-transformers
- Normalized embeddings for robust comparison
- Confidence scoring based on cosine similarity
- Domain-specific example bank for accurate routing
- Extensible design for adding new domains

### Performance Optimization & Monitoring
- 4-bit quantization for reduced memory footprint
- Efficient batching and padding
- GPU acceleration support
- Tensorboard integration for monitoring
- Automated performance tracking:
  - Response generation time
  - Router latency measurement
  - End-to-end inference timing
  - Memory usage profiling
- Accuracy metrics:
  - BLEU and ROUGE scores for response quality
  - Router accuracy and confusion matrix
  - Domain classification precision/recall
- Hyperparameter play:
  - For quicker responses, you can reduce the `max_length` for model.generate()
  - Accordingly adjusting max_length during training and other hyperparameter tweeks can fetch better response. 
  

## Directory Structure
```
My_qna/
├── data/                  # Training and evaluation data
├── training/             # Training scripts and utilities
├── inference/            # Inference pipeline
├── models/               # Saved model checkpoints
├── router/               # Router classification
├── docs/                 # Report for the submission
└── runs/                 # Training logs and metrics
```

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- 8GB+ RAM
- See requirements.txt for package dependencies

## Future Improvements

1. **Router Enhancement**:
   - Expand domain example bank
   - Fine-tune embedding model for domain specificity
   - Add support for multi-domain queries
   - Implement hierarchical routing for sub-domains

2. **Model Optimization**:
   - Experiment with different model architectures
   - Sweep over hyperparameters can be done for better performance. 
   - Implement model pruning and distillation
   - Add support for CPU-only deployment

3. **Performance Analysis**:
    - Add more sophisticated accuracy metrics
    - Implement A/B testing framework
    - Add automated regression testing
    - Enhance performance visualization

4. **Infrastructure**:
   - Add REST API interface
   - Implement batch processing
