# Query Router for Domain-Specific QA

This query router is designed to efficiently route incoming questions to the appropriate domain-specific QA system. It uses semantic similarity with a hybrid approach combining centroid-based and nearest-neighbor matching to determine the most relevant domain for a given query.

## Architecture

The router utilizes the following key components:

- **Sentence Transformer Model**: Uses the `all-MiniLM-L6-v2` model to generate embeddings for text. This model was chosen for its excellent balance of performance and efficiency.
- **Domain Embeddings**: Pre-computed embeddings for training examples from each domain, stored in a pickle file for quick loading.
- **Domain Centroids**: Average embeddings representing the "center" of each domain's semantic space, providing a global view of domain characteristics.
- **Hybrid Matching**: Combines centroid similarity (50%) and nearest neighbor matching (50%) for robust routing decisions.

### Why This Approach?

The hybrid matching approach was chosen because:
1. Centroid matching provides a high-level domain match based on overall semantic similarity
2. Nearest neighbor matching helps catch edge cases and specific examples that might be far from the centroid
3. The combination provides robustness against outliers while maintaining sensitivity to specific examples
4. The approach is computationally efficient since embeddings are pre-computed and centroids reduce the search space

## Training

### Data Requirements

Training data:
1. Organized by domain in separate JSON files (e.g., `training_qna_car.json`, `training_qna_sleep.json`)
2. Located in a `data` directory relative to the router
3. Formatted as follows:

```json
{
  "qna": [
    {
      "question": "Question text",
      "answer": "Answer text"
    }
    ...
  ]
}
```

Each domain should have sufficient examples to establish a good representation of the domain's semantic space.

### Training Process

1. **Data Loading**:
   - Reads domain-specific QnA pairs from JSON files
   - Combines question and answer text to create training examples
   - Normalizes text (strips whitespace, converts to lowercase)

2. **Embedding Generation**:
   - Uses sentence transformer to create embeddings for each example
   - Normalizes embeddings for consistent similarity computation
   
3. **Centroid Computation**:
   - Calculates mean embedding vector for each domain
   - Normalizes centroids for cosine similarity calculations

4. **Model Persistence**:
   - Saves both embeddings and centroids to a pickle file
   - Creates models directory if it doesn't exist
   - Enables quick loading in production

### Configuration

- **Model**: `all-MiniLM-L6-v2` sentence transformer (384-dimensional embeddings)
- **Confidence Threshold**: 0.5 (adjustable via constructor)
- **Similarity Weights**: 
  - Centroid similarity: 0.5
  - Nearest neighbor similarity: 0.5
- **File Paths**:
  - Default model path: `models/router_embeddings.pkl`
  - Training data path: `data/training_qna_{domain}.json`

## Usage

```python
from router import QueryRouter

# Initialize router (loads pre-trained model if available)
router = QueryRouter()

# Train if no saved embeddings exist
if not os.path.exists(router.model_path):
    router.compute_domain_embeddings()

# Route a single query
domain, confidence = router.route("What is REM sleep?")
print(f"Domain: {domain}, Confidence: {confidence}")

# Batch routing example
queries = [
    "How do hybrid engines work?",
    "What causes insomnia?",
    "What is the efficiency of modern systems?"
]

for query in queries:
    domain, conf = router.route(query)
    print(f"Query: {query}")
    print(f"Result: {domain} (confidence: {conf:.2f})")
```

## Performance Analysis

The router includes comprehensive evaluation capabilities:

### Accuracy Metrics
- Overall accuracy across all domains
- Per-domain accuracy breakdown
- Confidence score distribution analysis

### Built-in Testing
```python
# Run built-in tests
if __name__ == "__main__":
    router = QueryRouter()
    # This will run a suite of tests and print detailed metrics
```

Example output includes:
- Routing accuracy for test queries
- Confidence score distribution
- Example matches for clear and ambiguous queries

## Installation

1. Install required dependencies:
```bash
pip install sentence-transformers numpy
```

2. Initialize and train the router:
```python
router = QueryRouter()
router.compute_domain_embeddings()  # Only needed first time
```

## Future Improvements

Potential areas for enhancement:
- Support for dynamic domain addition without full retraining
- Automated threshold tuning based on validation data
- Integration of domain-specific keywords or rules
- Extended similarity metrics beyond cosine similarity
- Support for hierarchical domains
