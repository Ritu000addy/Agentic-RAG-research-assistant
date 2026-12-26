import httpx
from src.docintel.config import settings

r = httpx.get(
    "https://api.groq.com/openai/v1/models",
    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
)
print(sorted(m["id"] for m in r.json()["data"]))