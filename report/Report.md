# Brief Report: Multi-Domain LLM Specialization and Routing

## Approach

My solution addresses the problem of routing and answering open-domain queries pertaining to two distinct topics: **sleep science** and **history of cars**. The project consists of two main components:

1. **Domain-Specialized LLMs:**  
   - I fine-tuned two separate language models (“Model A” for sleep, “Model B” for cars) using domain-specific Q&A datasets.
   - The base model architecture can be `TinyLlama`, `phi-2`, or any resource-appropriate, instruction-tuned LLM. I leveraged lightweight parameter-efficient fine-tuning (LoRA/QLoRA) for each specialization.
   - I used 'TinyLlama-1.1B-Chat' also based on the limitation of my system where I was training. 

2. **Semantic Query Router:**  
   - I implemented a router based on the `sentence-transformers` `all-MiniLM-L6-v2` model.
   - This router embeds each incoming query and compares it to centroids & examples from each domain, assigning the query to the most likely domain and thus selecting the appropriate specialized model for inference.

**Workflow:**  
- Each user query is first routed using the semantic router.
- The predicted domain selects either the sleep-specialized or car-specialized model, which then generates the answer using its fine-tuned expertise.

---

## Key Choices & Reasoning

1. **Parameter-Efficient Fine-Tuning (LoRA/QLoRA):**  
   - **Why:** Full fine-tuning of modern LLMs is resource-consuming. LoRA/QLoRA enables rapid adaptation to each niche topic using less memory and compute, significantly reducing duplication while maintaining performance.

3. **Semantic Routing (vs. classifier or keyword rules):**  
   - **Why:** Classic classifiers need large labeled datasets, while semantic routing leverages the rich latent space representations of a well-trained encoder, making it robust to synonyms, phrasing, and new question forms.
   - The centroid/max similarity blend balances generality (domain average) and specificity (best individual match), improving reliability.
   -Embeddings are saved and loaded from disk rather than recomputing each run. This is good for usability and latency.

4. **Q&A Data Formatting:**  
   - I matched prompt/response format to each base model to leverage their instruction-following capability.

---

## Challenges Faced

- **Data Limitations:**  
   - Small domain-specific Q&A sets can make fine-tuning brittle (risk of overfitting, loss of generalization).
   - Need for careful formatting and validation split to ensure meaningful evaluation.

- **Router Sensitivity:**  
   - Some ambiguous queries have overlapping semantics and could be routed incorrectly if both domains share vocabulary (“What is efficiency?”).
   - Domain boundaries must be respected in the data for embeddings to be discriminative.

- **Evaluation:**  
   - Token-level metrics like BLEU and ROUGE can under-represent model quality due to their sensitivity to word choice; careful interpretation is needed.

- **Deployment Complexity:**  
   - Multiple models and routing logic require orchestration for scalable inference pipelines.

- **Resource Constraints with Larger Models:**  
   - Attempts to fine-tune larger models such as `phi-3-mini-4k-instruct` and full `phi-3` faced significant challenges due to limited GPU memory availability.
   - These models, while potentially offering higher accuracy and generation quality, were not feasible to train or deploy effectively within the hardware constraints.
   - Switching to smaller models like `TinyLlama-1.1B-Chat-v1.0` enabled stable fine-tuning with QLoRA and reasonable results, balancing performance and practicality.

---

## Potential Improvements

- **Data Augmentation:**  
   - Expand Q&A sets via paraphrasing, data synthesis, or retrieval-augmented generation, making fine-tuned models more robust.

- **Advanced Routing:**  
   - Fine-tune a small classifier head on top of semantic embeddings or use ensemble routing methods for greater accuracy in ambiguous cases.
   - Incorporate user feedback into routing refinement.

- **Unified Architecture (Multi-head or Modular LLM):**  
   - Experiment with a single model using adapters or prefix tuning for each domain, potentially dynamically switching in routing.

- **Evaluation Metrics:**  
   - Augment BLEU/ROUGE with embedding-based similarity metrics and human judgments for a more holistic review.

- **Real-World Testing:**  
   - Gather and analyze performance on truly out-of-distribution queries.

---

## Project Roadmap: Small/Medium/Large Effort Timelines

To guide further development and investment, here are three potential project timelines, each with increasing effort and scope. Each timeline includes key deliverables, components to be added, and expected improvements.

---

### **1. Small Effort (1-2 weeks) — Baseline Launch**

**Deliverable:**  
- Functional two-domain router and Q&A system for "car" and "sleep" queries using current codebase.

**Components:**
-  Clean up and freeze data schema for both Q&A and routing datasets.
- Polish router code: adjust confidence threshold, add command-line interface with logging.
-  Write comprehensive documentation (README, usage guide, and examples).
-  Set up basic unit/integration test suite for router and inference pipeline.
-  Deploy as a CLI or lightweight web API.

**Improvements:**
- Quick, reliable query routing for two domains.
- Clear setup and evaluation instructions for future contributors.
- Foundation for further enhancements.

---

### **2. Medium Effort (3-6 weeks) — Robustness & Extensibility**

**Deliverable:**  
- Production-ready, extensible multi-domain router with improved data and evaluation or Unified Architecture.

**Components:**
-  Expand router to support 3+ domains with dynamic loading (and/or domain config files).
-  Build for a Unified architecture with multi-head or modular LLM.
-  Integrate advanced search (e.g., FAISS) for fast example similarity if domain datasets grow.
-  Add human-in-the-loop ambiguous query logging and fallback handling.
-  Curate and expand the Q&A dataset for both domains (target: 100s of items each).
-  Expand evaluation to include user feedback, more metrics (embedding similarity, F1).
-  Containerize and deploy as a RESTful microservice for API integration.

**Improvements:**
- Handles more topics/domains seamlessly and efficiently.
- Clearer handling of ambiguous queries and data issues.
- More robust against data drift and future requirements.

---

### **3. Large Effort (2-3 months) — Full-Featured Production AI Assistant**

**Deliverable:**  
- Scalable, modular, maintainable AI assistant supporting many domains and advanced routing.

**Components:**
-  Modular router with plug-in support for supervised classifier/LLM-based fallback where appropriate.
-  Introduce active learning with live feedback loop: ambiguous and misrouted queries flagged for review, retraining pipeline.
-  Data pipeline for periodic retraining, data augmentation, and error analysis.
-  Add zero-shot or prompt-based large model routing as backup (for out-of-scope queries).
-  Secure web-based dashboard for admin query review, live metrics, and analytics.
-  Automated deployment, monitoring, and CI/CD.
-  UX: Deploy as full web portal and/or chatbot interface.
-  Scale system to thousands of Q&A entries and >5 domains.

**Improvements:**
- Production-grade resilience, monitoring, analytics, and user-friendly maintenance tools.
- Continuous system improvement with real user data.
- Scalable solution with strong foundations for future domains and feature integrations.

---


## Conclusion

Specializing LLMs per domain using parameter-efficient fine-tuning and dynamic routing is a powerful way to maximize both accuracy and resource efficiency when handling heterogeneous or unrelated user intents. While larger models theoretically offer improved quality, hardware constraints necessitate more efficient model selection and tuning strategies. Continuing data curation, evaluation enhancements, and scalable architecture design remain key to advancing domain-specialized conversational AI.
