import os
import logging
from dotenv import load_dotenv

# Our agent abstraction
from base_agent import create_agent

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    # Lazy import so environments without slack-bolt don't fail on import
    from slack_bolt.adapter.socket_mode import SocketModeHandler
    from slack_bolt import App

    slack_bot_token = os.getenv("SLACK_BOT_TOKEN")
    slack_app_token = os.getenv("SLACK_APP_TOKEN")  # starts with xapp-
    if not slack_bot_token or not slack_app_token:
        raise SystemExit("SLACK_BOT_TOKEN and SLACK_APP_TOKEN are required for conversational mode")

    # Create our communication agent backed by Standard Agent + Jentic
    agent = create_agent("slack")

    # Set up Slack Bolt app
    app = App(token=slack_bot_token)

    # Respond when the bot is mentioned
    @app.event("app_mention")
    def handle_mention(body, say):  # type: ignore
        user_text = body.get("event", {}).get("text", "").strip()
        channel = body.get("event", {}).get("channel")
        user = body.get("event", {}).get("user")

        if not channel or not user_text:
            return

        context = {"channel": channel, "user_id": user, "platform": "slack"}
        result = agent.handle_user_message(user_text, user or "", context)

        # Fallback if send_message returned failure; reply directly via say()
        if not result.get("success"):
            say(result.get("error_message_sent", "Sorry, something went wrong."))

    # Respond to direct messages
    @app.event("message")
    def handle_dm(body, say):  # type: ignore
        event = body.get("event", {})
        if event.get("channel_type") != "im":
            return
        user_text = event.get("text", "")
        channel = event.get("channel")
        user = event.get("user")
        if not channel or not user_text:
            return
        context = {"channel": channel, "user_id": user, "platform": "slack"}
        result = agent.handle_user_message(user_text, user or "", context)
        if not result.get("success"):
            say(result.get("error_message_sent", "Sorry, something went wrong."))

    logger.info("Starting Slack Socket Mode handler…")
    SocketModeHandler(app, slack_app_token).start()


if __name__ == "__main__":
    main()


