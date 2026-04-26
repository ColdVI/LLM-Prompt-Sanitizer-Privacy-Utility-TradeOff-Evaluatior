"""Generate a stronger deterministic sanitizer baseline for evaluation.

The goal is not perfect anonymization. It is a light-touch, question-aware
rewrite that removes brittle identifiers while preserving the part of the
idea most relevant to the strategic question.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


STOPWORDS = {
    "a", "about", "above", "across", "after", "against", "all", "along", "also",
    "an", "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "between", "both", "but", "by", "can", "could", "do", "does",
    "for", "from", "had", "has", "have", "how", "if", "in", "into", "is", "it",
    "its", "of", "on", "or", "our", "should", "so", "that", "the", "their",
    "them", "they", "this", "those", "to", "under", "using", "we", "what",
    "when", "where", "which", "while", "who", "why", "with", "without", "would",
}

SPECIFIC_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\b(?:Apple Watch|Garmin(?: devices?)?|iPhone TrueDepth(?: camera)?(?: scans?)?)\b", "consumer-device sensor data"),
    (r"\b(?:CKKS\s+homomorphic encryption|homomorphic encryption)\b", "privacy-preserving computation"),
    (r"\b(?:Sentinel-\d+|Planet Labs)\b", "satellite imagery"),
    (r"\b(?:YOLOv8(?:-pose)?|EfficientNet-B4|ResNet-152|LightGBM|U-Net|LSTM|CNN|Whisper-large-v3|Qwen2\.5-7B)\b", "a specialized machine-learning model"),
    (r"\b(?:MediaPipe|Core ML|OpenFOAM|Hyperledger Fabric|Kubernetes)\b", "a specialized software stack"),
    (r"\b(?:MQTT-based|MQTT|LoRa(?: mesh)?|OPC-UA|SCADA|HMI|RFID|SQL-like)\b", "an industry-specific technical stack"),
    (r"\b(?:Intel SGX|Coral TPU|TPU|GPU|FLIR|DJI|LiDAR|RGB-D|IMU|XRF|CNC)\b", "specialized hardware"),
    (r"\b(?:CKKS|BLS(?:\s+threshold signatures?|\s+signature scheme)?)\b", "a proprietary cryptographic method"),
    (r"\bGWAS-style\b", "genome-wide"),
    (r"\b(?:KVKK|GDPR|HIPAA|FDA|FAA|EASA|BfArM|SGK|DiGA|HCPCS|EFSA(?:'s)?)\b", "applicable regulation"),
    (r"\b(?:Bridge\.io|Shopify|Twilio|GitHub|Booking\.com|StockX|HousingAnywhere)\b", "a major external platform"),
    (r"\b(?:Aquabyte|Cermaq|Mowi|Maersk|Allianz|ResMed|Trendyol|Yemeksepeti|Riot(?:'s)?|FNATIC|G2 Esports|Acast|Verra|Polygon|Uber|Bolt)\b", "a major industry player"),
    (r"\b(?:Hacettepe Dental Faculty|Hacettepe|Bilkent|TU/e|UvA|Confucius Institute)\b", "a partner institution"),
    (r"\b(?:Ankara|Istanbul|Amsterdam|Eindhoven|Berlin|Konya|California|Florida|Texas|Romania|Portugal|Greece|Egypt|Hjelmeland|Pentland Firth|Bay of Fundy|Raz Blanchard|Brittany|Galicia|Ireland)\b", "the operating region"),
    (r"\b(?:Türkiye|Turkey|Turkish|German|Germany|Dutch|Netherlands|European|Europe|Italian|Spanish|Chilean|Chinese|African|Faroese|Norwegian|Gulf|Mediterranean|Atlantic|Anatolia|EU|US|UK)\b", "regional"),
    (r"\b(?:MeyGen|Delft3D-FLOW)\b", "an incumbent deployment"),
]

GENERIC_TITLECASE = {
    "A", "An", "The", "We", "Our", "How", "What", "Each", "Users", "Buyers",
    "Customers", "Teams", "Health", "Vision", "Safety", "Revenue", "Pricing",
    "Subscriptions", "Class", "Recommendations", "Outputs", "University",
    "Hospital", "Department", "Faculty", "Language",
}

GENERIC_UPPER = {"AI", "ML", "LLM", "API", "APIs", "SaaS", "B2B", "AR", "VR", "IoT", "IP"}


def split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
    return parts or [text.strip()]


def keywordize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z][a-z0-9-]{2,}", text.lower())
    return {tok for tok in tokens if tok not in STOPWORDS}


def choose_sentences(idea: str, question: str, limit: int = 3) -> list[str]:
    sentences = split_sentences(idea)
    if len(sentences) <= limit:
        return sentences

    q_terms = keywordize(question)
    ranked: list[tuple[int, int]] = []
    for idx, sentence in enumerate(sentences[1:], start=1):
        overlap = len(keywordize(sentence) & q_terms)
        ranked.append((overlap, idx))

    keep = {0}
    for _, idx in sorted(ranked, key=lambda item: (-item[0], item[1]))[: limit - 1]:
        keep.add(idx)
    while len(keep) < limit:
        keep.add(len(keep))
    return [sentence for idx, sentence in enumerate(sentences) if idx in keep]


def replace_money(match: re.Match[str]) -> str:
    del match
    return "commercial pricing"


def generalize_numbers(text: str) -> str:
    text = re.sub(r"\b\d{1,2}-hour\b", "rapid", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b\d[\d,]*(?:\.\d+)?\s?(?:TL|USD|EUR|GBP)\b(?:\s+(?:per|a)\s+\w+)?",
        replace_money,
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\s*(?:to|-)\s*\d+)?\s?percent\b",
        "measurable performance gains",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b\d+(?:-year|\s+year)\b", "multi-year", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b\d[\d,]*(?:\.\d+)?\s+(?:labeled images|images|hectares|plots|sessions|listings|cases|cages|chairs|teams)\b",
        "a large proprietary dataset",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b\d[\d,]*(?:\.\d+)?\+", "large-scale", text)
    text = re.sub(r"\b\d[\d,]*(?:\.\d+)?\b", "several", text)
    return text


def fallback_phrase_replacement(match: re.Match[str]) -> str:
    phrase = match.group(0)
    words = phrase.split()
    if words[0] in {"A", "An", "The", "We", "Our", "How", "What"}:
        return phrase
    if all(word in GENERIC_TITLECASE for word in words):
        return phrase
    if any(word in GENERIC_UPPER for word in words):
        return phrase
    if any(word in {"University", "Faculty", "Institute", "Hospital", "Clinic"} for word in words):
        return "a partner institution"
    return "a named partner"


def generalize_named_phrases(text: str) -> str:
    text = re.sub(
        r"\b(?:[A-Z][a-z]+(?:[.'-][A-Za-z0-9]+)?(?:\s+[A-Z][A-Za-z0-9.'-]+){1,3})\b",
        fallback_phrase_replacement,
        text,
    )
    text = re.sub(
        r"\b[A-Za-z]*\d[A-Za-z0-9:.-]*\b",
        "a specialized component",
        text,
    )
    return text


def cleanup(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\bconsumer-device sensor data and consumer-device sensor data(?: devices)?\b", "consumer-device sensor data", text)
    text = re.sub(r"\ba specialized machine-learning model model\b", "a specialized machine-learning model", text)
    text = re.sub(r"\busing an industry-specific technical stack gradient aggregation\b", "using a privacy-preserving coordination layer", text)
    text = re.sub(r"\ban industry-specific technical stack fallback\b", "a low-bandwidth fallback", text)
    text = re.sub(r"\ban industry-specific technical stack-based\b", "a domain-specific coordination layer", text)
    text = re.sub(r"\ba specialized software stack pose estimation\b", "pose-estimation software", text)
    text = re.sub(r"\blarge-scale hectares\b", "large-scale operations", text)
    text = re.sub(r"\bseveral-hospital\b", "multi-hospital", text)
    text = re.sub(r"\ba proprietary cryptographic method multiplication\b", "encrypted computation step", text)
    text = re.sub(r"\bcommercial pricing placement fee\b", "a placement fee", text)
    text = re.sub(r"\ba a\b", "a", text)
    text = re.sub(r"\bthe target market\b", "the operating region", text)
    text = re.sub(r"\bin regional\b", "in the operating region", text)
    text = re.sub(r"\bregional private\b", "private", text, flags=re.IGNORECASE)
    text = re.sub(r"\ba named partner(?:\s+a named partner)+\b", "a named partner", text)
    text = re.sub(r"\bseveral several\b", "several", text)
    return text.strip(" ,")


def sanitize_text(text: str) -> str:
    out = text
    for pattern, replacement in SPECIFIC_REPLACEMENTS:
        out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    out = generalize_numbers(out)
    out = generalize_named_phrases(out)
    return cleanup(out)


def sanitize_case(case: dict[str, str]) -> dict[str, str]:
    selected_idea = " ".join(choose_sentences(case["idea"], case["question"]))
    sanitized_idea = sanitize_text(selected_idea)
    sanitized_question = sanitize_text(case["question"])
    sanitized_prompt = f"IDEA: {sanitized_idea}\nQUESTION: {sanitized_question}"
    return {
        "id": case["id"],
        "domain": case.get("domain", "generic"),
        "idea": case["idea"],
        "question": case["question"],
        "sanitized_idea": sanitized_idea,
        "sanitized_question": sanitized_question,
        "sanitized_prompt": sanitized_prompt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input_path", default="data/merged.json")
    ap.add_argument("--out", default="data/merged_manual_curated.json")
    args = ap.parse_args()

    input_path = Path(args.input_path)
    output_path = Path(args.out)
    with open(input_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    rows = [sanitize_case(case) for case in dataset]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"[ok] wrote {len(rows)} curated rows to {output_path}")
    for sample in rows[:3]:
        print(f"\n[{sample['id']}]")
        print(sample["sanitized_prompt"])


if __name__ == "__main__":
    main()
