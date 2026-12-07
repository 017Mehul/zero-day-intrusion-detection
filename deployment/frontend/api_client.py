"""Server-side HTTP client for the dashboard's configured IDS API."""
import os

import requests


def request(method, path, **kwargs):
    if not path.startswith("/") or path.startswith("//"):
        raise ValueError("Expected an API path")
    origin = os.getenv("SA_ZD_NIDS_API_URL", "http://localhost:8000").rstrip("/")
    key = os.getenv("SA_ZD_NIDS_API_KEY", "")
    headers = {"X-API-Key": key} if key else {}
    return requests.request(method, f"{origin}/api/v1{path}", headers=headers, allow_redirects=False, **kwargs)
