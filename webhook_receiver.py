import hashlib
import hmac
import os

from fastapi import FastAPI, Header, HTTPException, Request
from prefect.client.orchestration import get_client

app = FastAPI(title="GitHub Webhook - Prefect")

DEPLOYMENT_ID = "7d7b73f7-df0f-49bc-bc65-598181fd8c82"


@app.get("/")
async def health():
    return {"status": "Webhook receiver is running"}


@app.post("/webhook")
async def github_webhook(
    request: Request,
    x_hub_signature_256: str = Header(default=""),
    x_github_event: str = Header(default=""),
):
    secret = os.getenv("GITHUB_WEBHOOK_SECRET")

    if not secret:
        raise HTTPException(
            status_code=500,
            detail="Webhook secret is not configured",
        )

    body = await request.body()

    expected_signature = (
        "sha256="
        + hmac.new(
            secret.encode(),
            body,
            hashlib.sha256,
        ).hexdigest()
    )

    if not hmac.compare_digest(expected_signature, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Invalid signature")

    if x_github_event != "push":
        return {"status": "ignored", "reason": "Not a push event"}

    payload = await request.json()

    if payload.get("repository", {}).get("full_name") != (
        "amiramhehdbi/ml-project-prefect"
    ):
        raise HTTPException(status_code=403, detail="Unknown repository")

    async with get_client() as client:
        flow_run = await client.create_flow_run_from_deployment(
            deployment_id=DEPLOYMENT_ID,
            parameters={},
        )

    return {
        "status": "accepted",
        "message": "Prefect deployment triggered",
        "flow_run_id": str(flow_run.id),
    }
