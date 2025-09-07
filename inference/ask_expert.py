#!/usr/bin/env python3
"""
Ask Expert - An interactive QA system for car and sleep related questions.

Run without arguments for interactive mode.

Examples:
    Interactive mode:
    $ python ask_expert.py
    $ python ask_expert.py --show-metrics

The system will continuously prompt for questions until you type 'exit' or 'quit'.
"""

import argparse
from inference.evaluate_inference_pipeline import answer_question, QueryRouter


def interactive_mode(router, show_metrics=False):
    print("Enter your question (type 'exit' or 'quit' to stop):\n")
    while True:
        user_input = input("Enter your question: ").strip()
        if user_input == "":
            # Skip empty inputs, prompt again
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Exiting Ask Expert. Goodbye!")
            break
        
        try:
            topic, confidence = router.route(user_input)
            response, metrics = answer_question(user_input)
            print(f"\nAnswer: {response}\n")
            print('################################################################################')
            
            if show_metrics:
                print("Performance Metrics:")
                print(f"- Router Time: {metrics.router_time:.3f}s")
                print(f"- Model Time: {metrics.model_time:.3f}s")
                print(f"- Total Time: {metrics.total_time:.3f}s")
                print(f"- Memory Used: {metrics.memory_used:.2f}MB\n")
        except Exception as e:
            print(f"Error processing question: {e}\n")


def main():
    parser = argparse.ArgumentParser(description='Ask a question about cars or sleep')
    parser.add_argument('--show-metrics', action='store_true', 
                        help='Show performance metrics for each response')
    
    args = parser.parse_args()
    router = QueryRouter()
    
    interactive_mode(router, show_metrics=args.show_metrics)
    
    return 0


if __name__ == "__main__":
    exit(main())
