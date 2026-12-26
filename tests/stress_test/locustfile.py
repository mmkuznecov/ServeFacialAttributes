import os
import random
from pathlib import Path

from locust import HttpUser, between, task


class FacialAttributesUser(HttpUser):
    wait_time = between(0.05, 0.2)
    images = tuple(
        p.read_bytes() for p in (Path(__file__).parents[1] / "test_images").glob("*.jpg")
    )
    profile = os.getenv("FACE_PROFILE", "fast")

    @task
    def analyze(self):
        headers = {"Content-Type": "image/jpeg"}
        if token := os.getenv("FACE_API_KEY"):
            headers["Authorization"] = f"Bearer {token}"
        with self.client.post(
            "/v1/analyze",
            params={"profile": self.profile},
            data=random.choice(self.images),
            headers=headers,
            timeout=35,
            catch_response=True,
        ) as response:
            if response.status_code == 200 and any(f["errors"] for f in response.json()["faces"]):
                response.failure("partial model failure")
