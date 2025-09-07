from sentence_transformers import SentenceTransformer
import numpy as np
import os
import pickle
import logging
from pathlib import Path
import json

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

class QueryRouter:
    def __init__(self, model_path: str = None):
        self.model_path = model_path or "models/router_embeddings.pkl"
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.domain_embeddings = {}
        self.domain_centroids = {}
        self.confidence_threshold = 0.5

        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        if os.path.exists(self.model_path):
            self.load_embeddings()

    def get_embeddings(self, texts):
        """Get sentence-transformer embeddings for a list of texts."""
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return np.array(embeddings)

    def load_training_data(self):
        data_dir = Path("data")
        domain_texts = {"car": [], "sleep": []}

        with open(data_dir / "training_qna_car.json") as f:
            car_data = json.load(f)
        for qa in car_data["qna"]:
            domain_texts["car"].append((qa.get("question", "") + " " + qa.get("answer", "")).strip().lower())

        with open(data_dir / "training_qna_sleep.json") as f:
            sleep_data = json.load(f)
        for qa in sleep_data["qna"]:
            domain_texts["sleep"].append((qa.get("question", "") + " " + qa.get("answer", "")).strip().lower())

        return domain_texts

    def compute_domain_embeddings(self):
        logger.info("Computing domain embeddings...")
        domain_texts = self.load_training_data()
        for domain, texts in domain_texts.items():
            embeddings = self.get_embeddings(texts)
            self.domain_embeddings[domain] = embeddings
            centroid = np.mean(embeddings, axis=0)
            self.domain_centroids[domain] = centroid / np.linalg.norm(centroid)
        self.save_embeddings()

    def save_embeddings(self):
        data = {'embeddings': self.domain_embeddings, 'centroids': self.domain_centroids}
        with open(self.model_path, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Embeddings saved to {self.model_path}")

    def load_embeddings(self):
        with open(self.model_path, 'rb') as f:
            data = pickle.load(f)
            self.domain_embeddings = data['embeddings']
            self.domain_centroids = data['centroids']
        logger.info(f"Embeddings loaded from {self.model_path}")

    def route(self, query: str) -> tuple[str, float]:
        """Route the query to appropriate domain based on semantic similarity."""
        if not self.domain_centroids:
            logger.warning("No embeddings found. Computing domain embeddings...")
            self.compute_domain_embeddings()
        query_embedding = self.get_embeddings([query.lower()])[0]
        similarities = {}
        max_similarities = {}
        for domain in self.domain_embeddings:
            centroid_sim = np.dot(query_embedding, self.domain_centroids[domain])
            example_sims = np.dot(self.domain_embeddings[domain], query_embedding)
            max_sim = np.max(example_sims)
            similarities[domain] = 0.5 * centroid_sim + 0.5 * max_sim
            max_similarities[domain] = max_sim
        predicted_domain = max(similarities, key=similarities.get)
        confidence = similarities[predicted_domain]

        if confidence >= self.confidence_threshold:
            return predicted_domain, confidence
        predicted_domain = "car" if max_similarities["car"] > max_similarities["sleep"] else "sleep"
        return predicted_domain, max(max_similarities["car"], max_similarities["sleep"])

# Example usage and testing code stays the same!


def analyze_confidence_distribution(confidence_scores):
    """Analyze the distribution of confidence scores."""
    if not confidence_scores:
        return
        
    scores = np.array(confidence_scores)
    print("\nConfidence Score Analysis")
    print("-" * 50)
    print(f"Mean: {np.mean(scores):.3f}")
    print(f"Median: {np.median(scores):.3f}")
    print(f"Std Dev: {np.std(scores):.3f}")
    print(f"Min: {np.min(scores):.3f}")
    print(f"Max: {np.max(scores):.3f}")
    
    # Show distribution in ranges
    ranges = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    print("\nScore Distribution:")
    for start, end in ranges:
        count = sum((scores >= start) & (scores < end))
        bar = "#" * int(count * 50 / len(scores))
        print(f"{start:.1f}-{end:.1f}: {bar} ({count})")

# Example usage
if __name__ == "__main__":
    router = QueryRouter()
    
    # Train if no saved embeddings exist
    if not os.path.exists(router.model_path):
        router.compute_domain_embeddings()
        print("\nComputed new domain embeddings")
    else:
        print("\nLoaded existing domain embeddings")
    
    # Example queries with expected domains
    test_queries = [
        ("What is REM sleep?", "sleep"),
        ("When was the first Ford Model T made?", "car"),
        ("How does caffeine affect sleep?", "sleep"),
        ("What's the most fuel efficient car?", "car"),
        ("Tell me about electric vehicles", "car"),
        ("Why do we dream?", "sleep"),
        ("What causes insomnia?", "sleep"),
        ("How do hybrid engines work?", "car"),
        ("What are sleep disorders?", "sleep"),
        ("What's the difference between diesel and gasoline engines?", "car")
    ]
    
    # Test routing
    print("\nTesting Query Router")
    print("=" * 50)
    
    correct = 0
    total = len(test_queries)
    
    print("\nRouting Results:")
    print("-" * 50)
    
    # Track performance by domain
    domain_metrics = {
        "car": {"correct": 0, "total": 0},
        "sleep": {"correct": 0, "total": 0}
    }
    
    for query, expected in test_queries:
        domain, conf = router.route(query)
        match = "✓" if domain == expected else "✗"
        print(f"\n{match} Query: {query}")
        print(f"  Expected: {expected}, Got: {domain} (confidence: {conf:.2f})")
        
        # Update metrics
        domain_metrics[expected]["total"] += 1
        if domain == expected:
            correct += 1
            domain_metrics[expected]["correct"] += 1
    
    # Print overall results
    print("\nOverall Results")
    print("=" * 50)
    print(f"Accuracy: {(correct/total)*100:.1f}% ({correct}/{total} correct)")
    
    # Print domain-specific results
    print("\nPer-Domain Results")
    print("-" * 50)
    for domain, metrics in domain_metrics.items():
        accuracy = (metrics["correct"] / metrics["total"]) * 100 if metrics["total"] > 0 else 0
        print(f"{domain.title()}: {accuracy:.1f}% ({metrics['correct']}/{metrics['total']} correct)")
    
    # Analyze confidence scores
    analyze_confidence_distribution([conf for _, conf in [router.route(q) for q, _ in test_queries]])
    
    # Show example matches
    print("\nExample Matches")
    print("-" * 50)
    print("\nSleep Domain Example:")
    domain, conf = router.route("What is REM sleep?")
    print("Query: What is REM sleep?")
    print(f"Result: {domain} (confidence: {conf:.2f})")
    
    print("\nCar Domain Example:")
    domain, conf = router.route("How do hybrid engines work?")
    print("Query: How do hybrid engines work?")
    print(f"Result: {domain} (confidence: {conf:.2f})")
    
    print("\nAmbiguous Query Example:")
    domain, conf = router.route("What is the efficiency of modern systems?")
    print("Query: What is the efficiency of modern systems?")
    print(f"Result: {domain} (confidence: {conf:.2f})")