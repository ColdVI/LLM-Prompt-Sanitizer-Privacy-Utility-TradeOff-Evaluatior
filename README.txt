Bilgehan: Sanitizer Setup
Perhat: Sanitizer Input/Output Utility Benchmarking
Anıl: Sanitizer Input/Output Utility Benchmarking
Erkam: Sanitizer Help
Buğra: Sanitizer Input/Output Privacy Benchmarking

Project Description:

Project Title: Evaluating the Privacy-Utility Trade-off of a Local LLM Prompt Sanitizer
1. Problem Statement
When individuals or companies use external Large Language Models (LLMs) to refine proprietary concepts—such as startup business models or product ideas—they risk leaking sensitive intellectual property (IP) to the model provider. The fundamental challenge is finding a way to protect this sensitive data before it leaves the local environment, without destroying the quality and usefulness of the target LLM's response.

2. Proposed Solution
This project develops an automated, locally hosted LLM sanitizer designed to mask sensitive details within a prompt before it is sent to an external LLM. The core objective is to mathematically quantify the trade-off between how well the local model hides the IP (Privacy) and how much value the user still gets from the target model's answer (Utility).

3. Methodology & Pipeline
The system architecture follows a distinct, five-step pipeline:

Dataset Generation: We construct a custom dataset consisting of raw startup ideas paired with specific analytical questions (e.g., "What is the best go-to-market strategy for this?").

Local Sanitization: A fine-tuned, local LLM acts as the sanitizer. It processes the original startup idea and outputs a "masked" version, intentionally obscuring the proprietary details.

Privacy Evaluation: We run a semantic analysis comparing the original startup idea directly against the masked idea. The semantic distance between the two generates our Privacy Score (lower similarity means better IP protection).

Target LLM Querying: We send both the original, raw prompt and the masked prompt to the same target LLM to generate two separate sets of answers.

Utility Evaluation: We run a final semantic analysis comparing the target LLM's response to the raw prompt against its response to the masked prompt. The semantic similarity between these two answers generates our Utility Score (higher similarity means the sanitizer preserved the core intent).
