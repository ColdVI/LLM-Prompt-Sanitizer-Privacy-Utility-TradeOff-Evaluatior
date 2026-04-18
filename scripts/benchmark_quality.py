import sys
import os
import asyncio
import pandas as pd
from faker import Faker
from time import time
import statistics

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.sanitization.redaction import RedactionSanitizer
from app.services.sanitization.pseudonymization import PseudonymizationSanitizer
from app.services.sanitization.generalization import GeneralizationSanitizer
from app.services.evaluation.privacy import PrivacyEvaluator
from app.services.evaluation.utility import UtilityScorer

fake = Faker()
Faker.seed(42)

def generate_data(num_samples=50):
    data = []
    for _ in range(num_samples):
        # Generate sentences with PII
        sentence = f"{fake.name()} from {fake.city()} works at {fake.company()} and emailed {fake.email()}."
        # Inject some medical terms for Generalization testing
        if _ % 3 == 0:
            sentence += " They were diagnosed with diabetes."
        elif _ % 3 == 1:
            sentence += " They have cancer."
        data.append(sentence)
    return data


# Thresholds
THRESHOLDS = {
    "Privacy": 0.90,
    "Utility": 0.60,
    "Latency": 100.0 # ms
}

def check_thresholds(results):
    print("\n--- Threshold Check ---")
    for res in results:
        strategy = res["Strategy"]
        print(f"\nStrategy: {strategy}")
        
        # Privacy
        if res["Avg Privacy"] >= THRESHOLDS["Privacy"]:
            print(f"  [PASS] Privacy: {res['Avg Privacy']} >= {THRESHOLDS['Privacy']}")
        else:
            print(f"  [FAIL] Privacy: {res['Avg Privacy']} < {THRESHOLDS['Privacy']}")
            
        # Utility
        if res["Avg Utility"] >= THRESHOLDS["Utility"]:
            print(f"  [PASS] Utility: {res['Avg Utility']} >= {THRESHOLDS['Utility']}")
        else:
            print(f"  [FAIL] Utility: {res['Avg Utility']} < {THRESHOLDS['Utility']}")

        # Latency
        if res["Latency (ms)"] <= THRESHOLDS["Latency"]:
            print(f"  [PASS] Latency: {res['Latency (ms)']}ms <= {THRESHOLDS['Latency']}ms")
        else:
            print(f"  [FAIL] Latency: {res['Latency (ms)']}ms > {THRESHOLDS['Latency']}ms")

from tqdm import tqdm

def run_benchmark():
    print("Generating synthetic data (5000 samples)...")
    dataset = generate_data(5000)
    
    strategies = {
        "Redaction": RedactionSanitizer(),
        "Pseudonymization": PseudonymizationSanitizer(),
        "Generalization": GeneralizationSanitizer()
    }
    
    privacy_eval = PrivacyEvaluator()
    utility_eval = UtilityScorer() 
    
    results = []

    print(f"Running benchmark on {len(dataset)} samples per strategy...\n")

    for name, sanitizer in tqdm(strategies.items(), desc="Strategies"):
        start_time = time()
        sanitized_texts = sanitizer.sanitize_batch(dataset)
        duration = time() - start_time
        avg_latency = (duration / len(dataset)) * 1000 # ms
        
        # Calculate Privacy
        privacy_scores = [privacy_eval.evaluate_privacy(o, s) for o, s in zip(dataset, sanitized_texts)]
        avg_privacy = statistics.mean(privacy_scores)
        
        # Calculate Utility
        utility_scores = utility_eval.u_embed_batch(dataset, sanitized_texts)
        avg_utility = statistics.mean(utility_scores)
        
        results.append({
            "Strategy": name,
            "Avg Privacy": round(avg_privacy, 3),
            "Avg Utility": round(avg_utility, 3),
            "Latency (ms)": round(avg_latency, 2)
        })

    df = pd.DataFrame(results)
    print(df.to_markdown(index=False))
    
    check_thresholds(results)
    
    # Save to file
    df.to_csv("benchmark_results.csv", index=False)
    with open("benchmark_report.md", "w") as f:
        f.write("# Privacy-Utility Trade-off Report\n\n")
        f.write(f"**Sample Size**: {len(dataset)}\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n## Analysis\n")
        f.write("- **Redaction**: High Privacy, Low Utility.\n")
        f.write("- **Pseudonymization**: High Privacy, Medium Utility.\n")
        f.write("- **Generalization**: Balanced approach (Simulated).\n")

if __name__ == "__main__":
    run_benchmark()
