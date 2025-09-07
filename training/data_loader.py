import json
import logging
from datasets import Dataset
from typing import Dict, List, Tuple
import random

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_item(item: Dict) -> Tuple[bool, str]:
    """Validate a single QA item"""
    if not isinstance(item, dict):
        return False, "Item is not a dictionary"
    
    required_fields = ["question", "answer", "model", "citation"]
    for field in required_fields:
        if field not in item:
            return False, f"Missing required field: {field}"
            
    if not isinstance(item["citation"], list):
        return False, "Citations must be a list"
        
    return True, ""

def format_citations(citations: List[Dict]) -> str:
    """Format citations into a structured string"""
    if not citations:
        return ""
        
    # formatted = "\nSources:\n"
    formatted = "\Summaries:\n"
    set = ()
    for i, citation in enumerate(citations, 1):
        title = citation.get("title", "Untitled")
        # source = citation.get("source", "No source")
        summary = citation.get("summary", "No summary")
        # formatted += f"{i}. {title} ({source})\n"
        formatted += f"{i}.{title} - {summary}\n"
    return formatted

def load_training_data(path: str, val_split: float = 0.1) -> Tuple[Dataset, Dataset]:
    """Load and process training data with validation split
    
    Args:
        path: Path to JSON data file
        val_split: Fraction of data to use for validation
        
    Returns:
        Tuple of (train_dataset, val_dataset)
    """
    logger.info(f"Loading data from {path}")
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load JSON data: {e}")
        raise
        
    if not isinstance(data, dict) or 'qna' not in data:
        raise ValueError("Invalid data format - expected dict with 'qna' key")
        
    rows = []
    invalid_count = 0
    
    for item in data['qna']:
        # Validate item
        is_valid, error = validate_item(item)
        if not is_valid:
            invalid_count += 1
            logger.warning(f"Invalid item: {error}")
            continue
            
        # Process training format if available
        if "training" in item and item["training"]:
            try:
                split = item["training"].split("<|assistant|>")
                prompt = split[0].replace("<|user|>", "").replace("</s>", "").strip()
                response = split[1].replace("</s>", "").strip() if len(split) > 1 else item["answer"]
            except Exception as e:
                logger.warning(f"Failed to process training format: {e}")
                prompt = item["question"]
                response = item["answer"]
        else:
            prompt = item["question"]
            response = item["answer"]
            
        # Add formatted citations
        citations = format_citations(item["citation"])
        
        rows.append({
            "prompt": prompt,
            "response": response,
            "summaries": citations ## Optional
        })
    
    logger.info(f"Processed {len(rows)} valid items ({invalid_count} invalid items skipped)")
    
    # Split into train/val
    random.shuffle(rows)
    split_idx = int(len(rows) * (1 - val_split))
    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:]
    
    logger.info(f"Split into {len(train_rows)} training and {len(val_rows)} validation examples")
    
    return Dataset.from_list(train_rows), Dataset.from_list(val_rows)