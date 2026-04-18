from locust import HttpUser, task, between
import json

class SanitizationUser(HttpUser):
    wait_time = between(1, 3)

    @task(3)
    def sanitize_redaction(self):
        payload = {
            "text": "John Doe from Chicago works at Google and has diabetes.",
            "strategy": "redaction"
        }
        self.client.post("/api/v1/sanitize", json=payload, name="Redaction")

    @task(3)
    def sanitize_pseudonymization(self):
        payload = {
            "text": "Jane Smith from New York emailed bob@example.com",
            "strategy": "pseudonymization"
        }
        self.client.post("/api/v1/sanitize", json=payload, name="Pseudonymization")

    @task(1)
    def sanitize_generalization(self):
        # This one uses the Mock/LLM path, might be slower
        payload = {
            "text": "Patient A has cancer and lives in Seattle.",
            "strategy": "generalization"
        }
        self.client.post("/api/v1/sanitize", json=payload, name="Generalization")
