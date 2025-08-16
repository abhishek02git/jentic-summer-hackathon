import os
import hmac
import hashlib
import json
import logging
import asyncio
from aiohttp import web
from dotenv import load_dotenv

from base_agent import create_agent

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


SLACK_SIGNING_SECRET = os.getenv("SLACK_SIGNING_SECRET", "").strip()


def _sign(secret: str, base_string: str) -> str:
    digest = hmac.new(secret.encode(), base_string.encode(), hashlib.sha256).hexdigest()
    return f"v0={digest}"


def verify_slack_signature(request: web.Request, raw_body: bytes) -> bool:
    if not SLACK_SIGNING_SECRET:
        # Allow running without verification in dev if secret not set
        return True

    timestamp = request.headers.get("X-Slack-Request-Timestamp")
    signature = request.headers.get("X-Slack-Signature")
    if not timestamp or not signature:
        return False

    base_string = f"v0:{timestamp}:{raw_body.decode('utf-8')}"
    computed = _sign(SLACK_SIGNING_SECRET, base_string)
    return hmac.compare_digest(computed, signature)


def create_app() -> web.Application:
    app = web.Application()
    agent = create_agent("slack")

    async def slack_events(request: web.Request) -> web.Response:
        raw_body = await request.read()

        # Parse early to handle Slack's URL verification quickly
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            return web.Response(status=400, text="bad request")

        # URL verification challenge (respond with plain text challenge)
        if payload.get("type") == "url_verification":
            challenge = payload.get("challenge", "")
            return web.Response(text=challenge, content_type="text/plain")

        # Verify signature for all non-verification requests
        if not verify_slack_signature(request, raw_body):
            return web.Response(status=401, text="invalid signature")

        # Event callback
        if payload.get("type") == "event_callback":
            event = payload.get("event", {})
            # Ignore bot messages to prevent loops
            if event.get("bot_id") or event.get("subtype") == "bot_message":
                return web.Response(text="ok")

            event_type = event.get("type")
            if event_type in ("app_mention", "message"):
                text = event.get("text", "")
                channel = event.get("channel")
                user = event.get("user")
                thread_ts = event.get("thread_ts") or event.get("ts")
                context = {"channel": channel, "user_id": user, "platform": "slack", "thread_ts": thread_ts}

                # Run sync handler off-thread to keep ack fast
                loop = asyncio.get_running_loop()

                def _run():
                    try:
                        agent.handle_user_message(text, user or "", context)
                    except Exception:
                        logger.exception("handle_user_message failed")

                loop.run_in_executor(None, _run)

            return web.Response(text="ok")

        return web.Response(text="ok")

    async def health(_: web.Request) -> web.Response:
        return web.Response(text="ok")

    # Route matches your Slack settings example
    app.router.add_post("/slack/action-endpoint", slack_events)
    app.router.add_get("/slack/action-endpoint", health)
    app.router.add_get("/healthz", health)
    return app


if __name__ == "__main__":
    port = int(os.getenv("PORT", "3000"))
    web.run_app(create_app(), host="0.0.0.0", port=port)


