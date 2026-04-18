from app.services.llm.base import LLMClient


class MockLLM(LLMClient):
    """Offline target-LLM stand-in. Deterministic per prompt (same prompt ->
    same response) so the identity-sanitizer sanity check (R_raw == R_san)
    holds and the pipeline is reproducible without API calls.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed

    def query(self, prompt: str) -> str:
        p = prompt.lower()

        themes = {
            "logistic": "For logistics scaling, focus on regional warehouses, cold-chain partners, and dynamic routing. Build redundancy into your cold-chain to handle spoilage incidents, and negotiate long-term contracts with last-mile carriers to keep costs predictable.",
            "market":   "For go-to-market, identify a beachhead segment, run small paid-acquisition pilots, and invest in a referral loop. Measure CAC and LTV early and iterate on pricing until you find a repeatable funnel.",
            "scal":     "To scale, invest in horizontal infrastructure early — queues, caches, and stateless services. Monitor P99 latency, not averages. Load test before launches, and budget for a dedicated reliability engineer.",
            "privacy":  "For privacy, apply data minimization, encrypt at rest and in transit, and audit access regularly. Publish a clear data retention policy, and involve a legal reviewer when touching regulated data.",
            "health":   "For a health-focused product, compliance with HIPAA or GDPR is critical. Partner with a regulated cloud provider, and establish an ethics review board early.",
            "food":     "For food delivery, logistics and freshness drive retention. Invest in sustainable packaging, and source seasonally to control costs.",
            "customer": "Talk to at least 50 prospective users before building. Identify the three most painful problems, prioritize them, and ship a narrow MVP.",
        }

        hits = [answer for key, answer in themes.items() if key in p]
        if not hits:
            return ("Start by clearly defining the problem and the target user. "
                    "Validate with customer interviews, build a minimum viable product, "
                    "and iterate based on usage data. Measure what matters and cut what doesn't.")

        primary = hits[0]
        tags = [" Track weekly cohorts.", " Revisit assumptions quarterly.",
                " Favor simple metrics.", ""]
        tag_idx = (hash(prompt) + self.seed) % len(tags)
        return primary + tags[tag_idx]
