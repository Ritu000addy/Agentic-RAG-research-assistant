import httpx
from dotenv import dotenv_values

cfg = dotenv_values(".env")
key = cfg["LANGSMITH_API_KEY"]
ws = cfg.get("LANGSMITH_WORKSPACE_ID", "")
base = "https://aws.api.smith.langchain.com/api/v1"

print("key prefix:", key[:8], "| workspace id length:", len(ws))

r = httpx.get(f"{base}/workspaces", headers={"x-api-key": key})
print("workspaces:", r.status_code, r.text[:400])

for label, h in [("no tenant", {"x-api-key": key}), ("with tenant", {"x-api-key": key, "x-tenant-id": ws})]:
    r = httpx.get(f"{base}/datasets", params={"limit": 1}, headers=h)
    print(label, r.status_code, r.text[:80])