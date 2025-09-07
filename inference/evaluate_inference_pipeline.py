from transformers import AutoModelForCausalLM, AutoTokenizer
import re
import time
from typing import Literal, Dict, Any, Tuple
from .visualization import plot_performance_metrics
from dataclasses import dataclass
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu
import torch
from router.router import QueryRouter
import evaluate

@dataclass
class PerformanceMetrics:
    router_time: float
    model_time: float
    total_time: float
    memory_used: float
    bleu_score: float = 0.0
    rouge_scores: Dict[str, float] = None
    
class PerformanceTracker:
    def __init__(self):
        self.metrics = []
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'])
    
    def calculate_memory(self) -> float:
        """Calculate GPU memory usage if available"""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024**2  # MB
        return 0.0
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for better comparison"""
        # Convert to lowercase
        text = text.lower()
        # Remove extra whitespace
        text = ' '.join(text.split())
        # Remove punctuation except periods
        text = re.sub(r'[^\w\s.]', '', text)
        return text
        
    def calculate_scores(self, prediction: str, reference: str) -> Tuple[float, Dict[str, float]]:
        """Calculate BLEU and ROUGE scores with preprocessing"""
        # Preprocess both texts
        clean_pred = self.preprocess_text(prediction)
        clean_ref = self.preprocess_text(reference)
        
        # For BLEU, use multiple reference translations when possible
        ref_sentences = [s.strip() for s in clean_ref.split('.') if s.strip()]
        pred_sentences = [s.strip() for s in clean_pred.split('.') if s.strip()]
        
        # Calculate BLEU with smoothing
        from nltk.translate.bleu_score import SmoothingFunction
        smoother = SmoothingFunction()
        bleu = sentence_bleu(
            [ref.split() for ref in ref_sentences],
            pred_sentences[0].split() if pred_sentences else [],
            smoothing_function=smoother.method2
        )
        
        # ROUGE scores with cleaned text
        rouge = self.rouge_scorer.score(clean_ref, clean_pred)
        rouge_dict = {
            'rouge1': rouge['rouge1'].fmeasure,
            'rouge2': rouge['rouge2'].fmeasure,
            'rougeL': rouge['rougeL'].fmeasure
        }

        return bleu, rouge_dict
        
    
    def add_metrics(self, metrics: PerformanceMetrics):
        self.metrics.append(metrics)
    
    def get_average_metrics(self) -> Dict[str, float]:
        """Calculate average metrics across all queries"""
        if not self.metrics:
            return {}
            
        avg_metrics = {
            'avg_router_time': sum(m.router_time for m in self.metrics) / len(self.metrics),
            'avg_model_time': sum(m.model_time for m in self.metrics) / len(self.metrics),
            'avg_total_time': sum(m.total_time for m in self.metrics) / len(self.metrics),
            'avg_memory': sum(m.memory_used for m in self.metrics) / len(self.metrics),
        }
        
        if any(m.bleu_score for m in self.metrics):
            avg_metrics['avg_bleu'] = sum(m.bleu_score for m in self.metrics) / len(self.metrics)
        
        # Calculate average ROUGE scores
        rouge_sums = {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
        rouge_count = 0
        for m in self.metrics:
            if m.rouge_scores:
                for key in rouge_sums:
                    rouge_sums[key] += m.rouge_scores[key]
                rouge_count += 1
        
        if rouge_count > 0:
            for key in rouge_sums:
                avg_metrics[f'avg_{key}'] = rouge_sums[key] / rouge_count
            
        return avg_metrics

# Initialize performance tracker
performance_tracker = PerformanceTracker()

SLEEP_MODEL_PATH = "models/sleep_model_final"
CAR_MODEL_PATH = "models/car_model_final"

# Initialize models with proper paths
sleep_tokenizer = AutoTokenizer.from_pretrained(SLEEP_MODEL_PATH)
sleep_model = AutoModelForCausalLM.from_pretrained(SLEEP_MODEL_PATH)
car_tokenizer = AutoTokenizer.from_pretrained(CAR_MODEL_PATH)
car_model = AutoModelForCausalLM.from_pretrained(CAR_MODEL_PATH)

def format_query(query: str) -> str:
    """Format query following the same format as training"""
    return f"<|user|>\n{query}</s>\n<|assistant|>"

def answer_question(query: str, reference: str = None) -> Tuple[str, PerformanceMetrics]:
    """Generate response for the given query using appropriate model"""
    try:
        start_time = time.time()
        
        # Route query to appropriate model
        router_start = time.time()
        router = QueryRouter()
        topic, conf = router.route(query)
        router_time = time.time() - router_start
        print(f"Topic: {topic}, Conf: {conf}, Router Time: {router_time:.3f}s")

        if topic == "sleep":
            tokenizer, model = sleep_tokenizer, sleep_model
        else:
            tokenizer, model = car_tokenizer, car_model
        
        # Format and tokenize input
        model_start = time.time()
        formatted_query = format_query(query)
        inputs = tokenizer(
            formatted_query,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        # Generate response
        output_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=256,
            temperature=0.5,  # Reduced temperature for more focused outputs
            top_p=0.9,       # Slightly reduced for better coherence
            top_k=50,        # Add top-k filtering
            num_beams=3,     # Add beam search
            no_repeat_ngram_size=3,  # Prevent repetition
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True
        )
        
        # Decode and clean response
        response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        response = response.replace(formatted_query, "").strip()
        
        # Calculate metrics
        model_time = time.time() - model_start
        total_time = time.time() - start_time
        memory_used = performance_tracker.calculate_memory()
        
        # Calculate accuracy metrics if reference is provided
        bleu_score = 0.0
        rouge_scores = None
        if reference:
            bleu_score, rouge_scores = performance_tracker.calculate_scores(response, reference)
        
        # Create metrics object
        metrics = PerformanceMetrics(
            router_time=router_time,
            model_time=model_time,
            total_time=total_time,
            memory_used=memory_used,
            bleu_score=bleu_score,
            rouge_scores=rouge_scores
        )
        
        # Add to tracker
        performance_tracker.add_metrics(metrics)
        
        return response, metrics
    except Exception as e:
        print(f"Error generating response: {str(e)}")
        return "I apologize, but I encountered an error while processing your question."

if __name__ == "__main__":
    # Test using actual training data examples for both sleep and car domains
    test_cases = [
        # Sleep domain examples
        {
            "question": "What is the definition of sleep and how does it differ from other states of consciousness?",
            "reference": "Sleep is a state of reduced mental and physical activity, during which consciousness is altered and certain sensory activity is inhibited. This is different from other states of consciousness, such as wakefulness, coma, or disorders of consciousness, because sleep still involves active brain patterns and the ability to react to stimuli, albeit to a lesser extent. Sleep is characterized by repeating periods of REM and non-REM sleep, and it serves important functions for overall health and well-being."
        },
        {
            "question": "What are the different stages of sleep, and what are their unique characteristics?",
            "reference": "The different stages of sleep include N1, N2, N3 (which are stages of non-REM sleep), and REM sleep.\n\nN1 is the lightest stage of sleep, marking the transition from wakefulness to sleep. During this stage, muscle activity and brain waves begin to slow down.\n\nN2 is a stage of light sleep before entering deeper sleep. Body temperature drops and heart rate slows.\n\nN3 is the deepest stage of sleep, also known as slow-wave sleep. It is during this stage that the body repairs and regrows tissues, builds bone and muscle, and strengthens the immune system. As the name suggests, brain waves during N3 are slower than in the other stages.\n\nREM sleep is the stage where most dreaming occurs. The brain becomes more active while the body experiences temporary paralysis, except for the eyes, which dart back and forth rapidly under the eyelids. This stage is important for memory consolidation and learning."
        },
        {
            "question": "How does sleep affect the body's physiological processes, such as hormone regulation and immune function?",
            "reference": "Sleep affects the body's physiological processes by promoting anabolic states that help restore various systems, including the endocrine and immune systems. During sleep, hormones are released and regulated, contributing to growth, appetite, and stress management. Additionally, sleep supports immune function by enabling the body to repair and regenerate tissues, making it better equipped to fight infections and diseases."
        },
        # Car domain examples
        {
            "question": "What are the main components of a car's engine and how do they work together?",
            "reference": "The main components of a car engine include the engine block, pistons, crankshaft, camshaft, and valves. The engine block houses the cylinders where pistons move up and down. The crankshaft converts this linear motion into rotational motion. The camshaft controls the opening and closing of valves, which manage the flow of air/fuel mixture into the cylinders and exhaust gases out. These components work together in a four-stroke cycle (intake, compression, combustion, exhaust) to convert fuel into mechanical energy that powers the vehicle."
        },
        {
            "question": "How does a car's transmission system work and what are its main functions?",
            "reference": "A car's transmission system transfers power from the engine to the wheels while allowing for different gear ratios. It consists of the clutch (in manual transmissions), gearbox, driveshaft, and differential. The transmission allows the engine to operate at optimal RPM ranges while providing different speeds and power outputs. In automatic transmissions, a torque converter replaces the clutch, and gear changes are handled by hydraulic systems and computer controls. The main functions include converting engine power to usable torque, enabling different speeds, and allowing the car to stop without stalling the engine."
        },
        {
            "question": "What are the key components of a car's braking system and how do they function?",
            "reference": "A car's braking system consists of brake pedal, master cylinder, brake lines, calipers, and brake pads/rotors or drums. When the brake pedal is pressed, the master cylinder converts this mechanical force into hydraulic pressure in the brake lines. In disc brakes, this pressure causes calipers to squeeze brake pads against rotors, creating friction to slow the wheels. In drum brakes, brake shoes press against the drum's inner surface. The system also includes various safety features like anti-lock braking systems (ABS) that prevent wheel lockup during emergency braking."
        }
    ]
    
    print("\nRunning inference with performance monitoring...")
    
    # Track router accuracy
    router_decisions = {'correct': 0, 'total': 0}
    
    for case in test_cases:
        print(f"\nQuestion: {case['question']}")
        
        # Get router's decision
        router = QueryRouter()
        topic, confidence = router.route(case['question'])
        print(f"Router Decision: {topic} (confidence: {confidence:.3f})")
        
        # Expected topic based on test case order (first 3 are sleep, last 3 are car)
        expected_topic = "sleep" if test_cases.index(case) < 3 else "car"
        if topic == expected_topic:
            router_decisions['correct'] += 1
        router_decisions['total'] += 1
        
        # Get model response and metrics
        response, metrics = answer_question(case['question'], case['reference'])
        print(f"Answer: {response}")
        print(f"Performance Metrics:")
        print(f"- Router Time: {metrics.router_time:.3f}s")
        print(f"- Model Time: {metrics.model_time:.3f}s")
        print(f"- Total Time: {metrics.total_time:.3f}s")
        print(f"- Memory Used: {metrics.memory_used:.2f}MB")
        if metrics.bleu_score:
            print(f"- BLEU Score: {metrics.bleu_score:.3f}")
        if metrics.rouge_scores:
            print("- ROUGE Scores:")
            for metric, score in metrics.rouge_scores.items():
                print(f"  {metric}: {score:.3f}")
    
    # Print final results
    print("\nRouter Accuracy Assessment:")
    accuracy = (router_decisions['correct'] / router_decisions['total']) * 100
    print(f"Correct Classifications: {router_decisions['correct']}/{router_decisions['total']} ({accuracy:.1f}%)")
    
    print("\nAverage Metrics:")
    avg_metrics = performance_tracker.get_average_metrics()
    for metric, value in avg_metrics.items():
        print(f"{metric}: {value:.3f}")
        
    # Generate visualization
    plot_performance_metrics(avg_metrics)
    print("\nPerformance metrics plot saved as 'performance_metrics.png'")

