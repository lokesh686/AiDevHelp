"""Diagnose the exact error from the running API."""
import httpx, json

r = httpx.post(
    "http://localhost:8000/api/chat",
    json={"message": "say hi"},
    timeout=90,
)
print("Status:", r.status_code)
print("Response:", r.text[:1000])
