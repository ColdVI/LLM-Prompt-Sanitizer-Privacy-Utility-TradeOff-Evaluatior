import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import List

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.sanitization.redaction import RedactionSanitizer
from app.services.evaluation.privacy import PrivacyEvaluator
from app.services.evaluation.utility import UtilityScorer
from faker import Faker

fake = Faker()
Faker.seed(42)

def generate_varied_data(num_samples=100):
    data = []
    for _ in range(num_samples):
        # Richer data with more entity types
        sent = f"{fake.name()} lives in {fake.city()}, works at {fake.company()} and can be reached at {fake.email()}. Date: {fake.date()}."
        data.append(sent)
    return data

class TunableRedactor(RedactionSanitizer):
    def __init__(self, entities_to_mask: List[str]):
        super().__init__()
        self.entities = entities_to_mask

    def sanitize(self, text: str) -> str:
        doc = self.nlp(text)
        sanitized_text = text
        for ent in reversed(doc.ents):
            if ent.label_ in self.entities:
               replacement = f"[{ent.label_}]"
               sanitized_text = sanitized_text[:ent.start_char] + replacement + sanitized_text[ent.end_char:]
        return sanitized_text

from tqdm import tqdm

def run_visualization():
    print("Generating data for visualization (1000 samples)...")
    dataset = generate_varied_data(1000)
    
    # Define "Sensitivity Levels" (Parametric Analysis)
    levels = {
        "Baseline (None)": [],
        "Low (Person Only)": ["PERSON"],
        "Medium (Person+Email)": ["PERSON", "EMAIL"],
        "High (All PII)": ["PERSON", "EMAIL", "ORG", "GPE", "LOC", "DATE"]
    }
    
    privacy_eval = PrivacyEvaluator()
    utility_eval = UtilityScorer()
    
    results = []

    print("Running sensitivity analysis...")
    for level_name, entities in tqdm(levels.items(), desc="Processing Levels"):
        redactor = TunableRedactor(entities)
        sanitized = [redactor.sanitize(txt) for txt in dataset]
        
        # Calculate Metrics
        priv_scores = [privacy_eval.evaluate_privacy(o, s) for o, s in zip(dataset, sanitized)]
        util_scores = utility_eval.u_embed_batch(dataset, sanitized)
        
        avg_priv = sum(priv_scores) / len(priv_scores)
        avg_util = sum(util_scores) / len(util_scores)
        
        results.append({
            "Level": level_name,
            "Privacy": avg_priv,
            "Utility": avg_util
        })

    df = pd.DataFrame(results)
    print(df)

    # Plotting
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Scatter Plot with Line
    sns.lineplot(data=df, x="Privacy", y="Utility", marker="o", markersize=10, sort=False)
    
    # Annotate points
    for i, row in df.iterrows():
        plt.text(row["Privacy"]+0.01, row["Utility"]+0.01, row["Level"], 
                 fontsize=10, weight='bold')

    plt.title("Privacy-Utility Trade-off Curve (Sensitivity Analysis)")
    plt.xlabel("Privacy Score (Higher is Better)")
    plt.ylabel("Utility Score (Higher is Better)")
    plt.xlim(-0.1, 1.2)
    plt.ylim(0.4, 1.1)
    
    plt.savefig("tradeoff_graph.png")
    print("\nGraph saved to 'tradeoff_graph.png'")

if __name__ == "__main__":
    run_visualization()
