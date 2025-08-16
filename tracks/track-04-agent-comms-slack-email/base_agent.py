#!/usr/bin/env python3
"""
Base Communication Agent Template

This is a starting template for building your communication agent.
Implement the methods below to create your own platform integration.
"""

import os
import sys
import logging
import json
import asyncio
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod
from dotenv import load_dotenv
try:
    from openai import OpenAI  # OpenAI Python SDK v1
except Exception:
    OpenAI = None  # Optional; we handle absence gracefully

# Add standard-agent to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'standard-agent'))

# Standard Agent integration
try:
    from agents.prebuilt import ReWOOAgent
    STANDARD_AGENT_AVAILABLE = True
except ImportError:
    STANDARD_AGENT_AVAILABLE = False
    print("⚠️  Standard Agent not available. Check standard-agent directory and install deps: pip install -r requirements.txt")

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseCommunicationAgent(ABC):
    """
    Base class for communication agents.
    
    Implement this interface for your chosen platform (Slack, Email, SMS, etc.)
    """
    
    def __init__(self):
        """Initialize your communication agent."""
        # Initialize Standard Agent if available
        self.agent = None
        # Initialize Jentic SDK (available for tools and optional LLM proxy)
        self.jentic = None
        try:
            from jentic import Jentic  # type: ignore
            self.jentic = Jentic()
        except Exception as e:
            logger.info(f"Jentic SDK not available at init: {e}")
        if STANDARD_AGENT_AVAILABLE:
            try:
                model = os.getenv('LLM_MODEL', 'gpt-4')
                self.agent = ReWOOAgent(model=model)
                logger.info(f"✅ Standard Agent initialized with model: {model}")
            except Exception as e:
                logger.error(f"❌ Failed to initialize Standard Agent: {e}")
        
        # TODO: Initialize your platform-specific client here
        # Example:
        # self.client = YourPlatformClient(api_key=os.getenv('YOUR_API_KEY'))
    
    @abstractmethod
    def test_connection(self) -> bool:
        """
        Test connection to your communication platform.
        
        Returns:
            bool: True if connection successful, False otherwise
        """
        # TODO: Implement connection test for your platform
        # Example:
        # try:
        #     response = self.client.test_auth()
        #     return response.get('ok', False)
        # except Exception as e:
        #     logger.error(f"Connection test failed: {e}")
        #     return False
        pass
    
    @abstractmethod
    def send_message(self, recipient: str, message: str, **kwargs) -> Dict[str, Any]:
        """
        Send a message through your platform.
        
        Args:
            recipient: Platform-specific recipient identifier (channel, email, phone, etc.)
            message: Text message to send
            **kwargs: Platform-specific options (thread_id, priority, etc.)
        
        Returns:
            dict: Result with 'success' boolean and additional info
        """
        # TODO: Implement message sending for your platform
        # Example:
        # try:
        #     response = self.client.send_message(
        #         recipient=recipient,
        #         text=message,
        #         **kwargs
        #     )
        #     return {'success': True, 'message_id': response.get('id')}
        # except Exception as e:
        #     logger.error(f"Failed to send message: {e}")
        #     return {'success': False, 'error': str(e)}
        pass
    
    def process_agent_query(self, query: str, user_context: Optional[Dict] = None) -> str:
        """
        Process a query using Standard Agent.
        
        Args:
            query: User's question or request
            user_context: Optional context about the user/conversation
        
        Returns:
            str: Agent's response
        """
        # If user wants to bypass Standard Agent and use a Jentic-powered Agent (OpenAI + Jentic Tools)
        use_jentic_agent = os.getenv('USE_JENTIC_AGENT', 'false').strip().lower() == 'true'
        if use_jentic_agent:
            ja = self._jentic_agent_respond(query, user_context)
            if ja is not None:
                return ja

        # If user wants to bypass Standard Agent and use Jentic LLM tool or OpenAI directly
        use_jentic_llm = os.getenv('USE_JENTIC_LLM', 'false').strip().lower() == 'true' or bool(os.getenv('JENTIC_LLM_TOOL_ID'))
        if use_jentic_llm:
            jentic_resp = self._jentic_respond(query, user_context)
            if jentic_resp is not None:
                return jentic_resp

        # If user wants to bypass Standard Agent and use OpenAI directly
        use_openai_direct = os.getenv('USE_OPENAI_DIRECT', 'false').strip().lower() == 'true'
        if use_openai_direct:
            return self._openai_respond(query)
        
        if not self.agent:
            # Fallback to OpenAI directly if available
            return self._openai_respond(query)
        
        try:
            # TODO: You can enhance this with context management
            # For now, it's a simple query processing
            response = self.agent.solve(query)
            return response
        except Exception as e:
            logger.error(f"Agent processing failed: {e}")
            # Fallback to OpenAI on error if configured
            return self._openai_respond(query, error_prefix=str(e))

    def _jentic_agent_respond(self, query: str, user_context: Optional[Dict] = None) -> Optional[str]:
        """Conversational loop using OpenAI function calling with Jentic search+execute."""
        if OpenAI is None or self.jentic is None:
            return None
        try:
            # 1) Discover relevant tools for this query
            from jentic.lib.models import SearchRequest, ExecutionRequest  # type: ignore
            filter_by_credentials_env_val = os.getenv("JENTIC_FILTER_BY_CREDENTIALS", "false").strip().lower()
            filter_by_credentials = filter_by_credentials_env_val == "true"
            top_k = int(os.getenv('JENTIC_SEARCH_TOP_K', '10'))
            search_resp = asyncio.run(self.jentic.search(SearchRequest(query=query, limit=top_k, filter_by_credentials=filter_by_credentials)))
            results = getattr(search_resp, 'results', []) or []

            # 2) Convert to OpenAI tool specs (function calling)
            tools: list[dict[str, Any]] = []
            for r in results:
                schema = r.model_dump(exclude_none=False)
                tool_id = schema.get('workflow_id') or schema.get('operation_uuid') or schema.get('id')
                if not tool_id:
                    continue
                name = str(tool_id).replace('-', '_')  # function name must be a valid identifier
                description = schema.get('description') or schema.get('summary') or ''
                inputs = (schema.get('inputs') or {})
                parameters = {
                    "type": "object",
                    "properties": inputs.get('properties') or {},
                    "required": inputs.get('required') or [],
                }
                tools.append({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description[:512],
                        "parameters": parameters,
                    },
                    # Keep original id for execution mapping
                    "_jentic_id": tool_id,
                })

            # Map function name -> original id
            name_to_id = {t["function"]["name"]: t["_jentic_id"] for t in tools}
            # Drop private metadata before sending to OpenAI
            openai_tools = [{"type": t["type"], "function": t["function"]} for t in tools]

            client = OpenAI()
            model = os.getenv('LLM_MODEL', 'gpt-4o-mini')
            system_prompt = os.getenv('SYSTEM_PROMPT', 'You are a helpful assistant. Use tools when helpful.')
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ]

            max_loops = int(os.getenv('JENTIC_AGENT_MAX_LOOPS', '4'))
            for _ in range(max_loops):
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=openai_tools if openai_tools else None,
                    tool_choice="auto" if openai_tools else None,
                )
                msg = resp.choices[0].message
                content = (msg.content or "").strip() if hasattr(msg, 'content') else ""
                tool_calls = getattr(msg, 'tool_calls', None)

                # If the model returned a final answer
                if not tool_calls:
                    return content

                # Execute tool calls and append the results back
                assistant_tool_call_message = {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [],
                }
                tool_result_messages: list[dict[str, Any]] = []

                for call in tool_calls:
                    fn = getattr(call, 'function', None)
                    if not fn:
                        continue
                    func_name = getattr(fn, 'name', '')
                    args_raw = getattr(fn, 'arguments', '{}')
                    try:
                        args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                    except Exception:
                        args = {}
                    tool_id = name_to_id.get(func_name)
                    result_payload: Any
                    try:
                        if tool_id:
                            exec_resp = asyncio.run(self.jentic.execute(ExecutionRequest(id=tool_id, inputs=args)))
                            result_payload = getattr(exec_resp, 'output', None)
                            if not getattr(exec_resp, 'success', False):
                                result_payload = {"error": getattr(exec_resp, 'error', 'Execution failed')}
                        else:
                            result_payload = {"error": f"Unknown tool: {func_name}"}
                    except Exception as exec_err:
                        result_payload = {"error": str(exec_err)}

                    assistant_tool_call_message["tool_calls"].append({
                        "id": getattr(call, 'id', func_name),
                        "type": "function",
                        "function": {"name": func_name, "arguments": json.dumps(args)},
                    })
                    tool_result_messages.append({
                        "role": "tool",
                        "tool_call_id": getattr(call, 'id', func_name),
                        "name": func_name,
                        "content": json.dumps(result_payload)[:4000],
                    })

                messages.append(assistant_tool_call_message)
                messages.extend(tool_result_messages)

            # Fallback: return last content if any
            return content or ""
        except Exception as e:
            logger.error(f"Jentic Agent loop failed: {e}")
            return f"I encountered an error processing your request: {str(e)}"

    def _jentic_respond(self, query: str, user_context: Optional[Dict] = None) -> Optional[str]:
        """Use a Jentic workflow as an LLM proxy (requires JENTIC_LLM_TOOL_ID)."""
        if not self.jentic:
            return None
        tool_id = os.getenv('JENTIC_LLM_TOOL_ID')
        if not tool_id:
            return None
        input_key = os.getenv('JENTIC_LLM_INPUT_KEY', 'prompt')
        extra_params_raw = os.getenv('JENTIC_LLM_EXTRA_PARAMS', '').strip()
        params: Dict[str, Any] = {input_key: query}
        if extra_params_raw:
            try:
                params.update(json.loads(extra_params_raw))
            except Exception:
                pass
        # Optionally pass minimal context
        if user_context:
            params.setdefault('context', user_context)
        try:
            from jentic.lib.models import ExecutionRequest  # type: ignore
            result = asyncio.run(self.jentic.execute(ExecutionRequest(id=tool_id, inputs=params)))
            if not getattr(result, 'success', False):
                err = getattr(result, 'error', 'Execution failed')
                return f"❌ {err}"
            output = getattr(result, 'output', None)
            if isinstance(output, (dict, list)):
                return json.dumps(output)
            return str(output) if output is not None else ""
        except Exception as exc:
            logger.error(f"Jentic LLM execution failed: {exc}")
            return f"I encountered an error processing your request: {str(exc)}"

    def _openai_respond(self, query: str, error_prefix: Optional[str] = None) -> str:
        """Simple OpenAI Chat API fallback for conversational responses."""
        if OpenAI is None:
            return f"{'Error: ' + error_prefix + '. ' if error_prefix else ''}OpenAI SDK not available. Set USE_OPENAI_DIRECT=false or install openai."
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            return f"{'Error: ' + error_prefix + '. ' if error_prefix else ''}Missing OPENAI_API_KEY."
        try:
            client = OpenAI()
            model = os.getenv('LLM_MODEL', 'gpt-4o-mini')
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": query},
                ],
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.error(f"OpenAI response failed: {exc}")
            return f"I encountered an error processing your request: {str(exc)}"
    
    def format_message(self, message: str, message_type: str = "default") -> str:
        """
        Format message for your platform.
        
        Args:
            message: Raw message content
            message_type: Type of message (response, error, notification, etc.)
        
        Returns:
            str: Formatted message
        """
        # TODO: Implement platform-specific formatting
        # Examples:
        # - For Slack: Add emojis, format with markdown
        # - For Email: Add HTML formatting, subject line
        # - For SMS: Truncate to character limits
        
        # Basic implementation - you should enhance this
        if message_type == "error":
            return f"❌ {message}"
        elif message_type == "success":
            return f"✅ {message}"
        else:
            return message
    
    def handle_user_message(self, user_message: str, user_id: str, platform_context: Dict) -> Dict[str, Any]:
        """
        Handle incoming message from user.
        
        Args:
            user_message: Message text from user
            user_id: Platform-specific user identifier
            platform_context: Platform-specific context (channel, thread, etc.)
        
        Returns:
            dict: Response to send back to user
        """
        # TODO: Implement your message handling logic
        # This is where you'd:
        # 1. Parse the user message
        # 2. Determine if it needs agent processing
        # 3. Process with agent if needed
        # 4. Format response appropriately
        # 5. Send response back to user
        
        # Basic example implementation:
        try:
            # Optional: direct Jentic commands
            # - "search <query>": search Jentic for tools
            # - "run <tool_id> {json}": execute a Jentic tool with parameters
            lower = user_message.strip()
            if lower.lower().startswith("search ") and hasattr(self, "jentic_search"):
                query = user_message.split(" ", 1)[1]
                search_text = self.jentic_search(query)
                agent_response = search_text
            elif lower.lower().startswith("run ") and hasattr(self, "jentic_execute"):
                try:
                    parts = user_message.split(" ", 2)
                    tool_id = parts[1]
                    params = json.loads(parts[2]) if len(parts) > 2 else {}
                except Exception:
                    tool_id, params = "", {}
                if tool_id:
                    agent_response = self.jentic_execute(tool_id, params)
                else:
                    agent_response = "Usage: run <tool_id> {json_params}"
            else:
                # Process general query with Standard Agent
                agent_response = self.process_agent_query(user_message)
            
            # Format response
            formatted_response = self.format_message(agent_response, "response")
            
            # Send response (you'll need to adapt recipient format)
            # Support threaded replies via optional 'thread_ts' in platform_context
            result = self.send_message(
                recipient=platform_context.get('channel', user_id),
                message=formatted_response,
                thread_ts=platform_context.get('thread_ts')
            )
            
            return {
                'success': result.get('success', False),
                'response_sent': formatted_response,
                'original_query': user_message
            }
            
        except Exception as e:
            error_message = self.format_message(
                f"Sorry, I encountered an error: {str(e)}", 
                "error"
            )
            return {
                'success': False,
                'error': str(e),
                'error_message_sent': error_message
            }

# Example implementation starter for Slack
class SlackAgent(BaseCommunicationAgent):
    """
    Slack communication agent implementation.
    
    TODO: Complete this implementation for Slack integration.
    """
    
    def __init__(self):
        super().__init__()
        
        # Initialize Slack client if available
        self.slack_client = None
        slack_token = os.getenv('SLACK_BOT_TOKEN')
        if slack_token:
            try:
                from slack_sdk import WebClient  # type: ignore
                self.slack_client = WebClient(token=slack_token)
            except Exception as e:
                logger.error(f"Failed to initialize Slack client: {e}")

        # Initialize Jentic SDK (optional direct usage)
        self._jentic = None
        try:
            from jentic import Jentic  # type: ignore
            self._jentic = Jentic()
        except Exception as e:
            logger.info("Jentic SDK not available for direct commands; Standard Agent may still use it internally: %s", e)
    
    def test_connection(self) -> bool:
        """Test Slack connection."""
        if not self.slack_client:
            return False
        try:
            auth = self.slack_client.auth_test()
            return bool(auth.get("ok"))
        except Exception as e:
            logger.error(f"Slack auth test failed: {e}")
            return False
    
    def send_message(self, recipient: str, message: str, **kwargs) -> Dict[str, Any]:
        """Send message to Slack channel or user."""
        if not self.slack_client:
            return {'success': False, 'error': 'Slack client not configured'}
        try:
            blocks = kwargs.pop("blocks", None)
            thread_ts = kwargs.pop("thread_ts", None)
            response = self.slack_client.chat_postMessage(
                channel=recipient,
                text=message,
                blocks=blocks,
                thread_ts=thread_ts,
                **kwargs
            )
            return {'success': bool(response.get('ok', False)), 'message_ts': response.get('ts')}
        except Exception as e:
            logger.error(f"Failed to send Slack message: {e}")
            return {'success': False, 'error': str(e)}
    
    def format_message(self, message: str, message_type: str = "default") -> str:
        """Format message for Slack (with emojis, markdown, etc.)"""
        # TODO: Add Slack-specific formatting
        # Hint: Slack supports markdown-like formatting
        if message_type == "error":
            return f"🚨 *Error:* {message}"
        elif message_type == "response":
            return f"🤖 {message}"
        return message

    # ---- Jentic direct helpers ----
    def jentic_search(self, query: str, top_k: int = 5) -> str:
        if not self._jentic:
            return "Jentic SDK not configured."
        try:
            from jentic.lib.models import SearchRequest  # type: ignore
            filter_by_credentials_env_val = os.getenv("JENTIC_FILTER_BY_CREDENTIALS", "false").strip().lower()
            filter_by_credentials = filter_by_credentials_env_val == "true"
            resp = asyncio.run(self._jentic.search(SearchRequest(query=query, limit=top_k, filter_by_credentials=filter_by_credentials)))
            if not resp or not getattr(resp, 'results', None):
                return "No tools found."
            lines = []
            for r in resp.results[:top_k]:
                model = r.model_dump(exclude_none=False)
                tool_id = model.get('workflow_id') or model.get('operation_uuid') or model.get('id')
                name = model.get('summary') or model.get('path') or 'Unnamed'
                api = model.get('api_name', 'unknown')
                desc = model.get('description') or ''
                lines.append(f"• {tool_id} — {name} (API: {api}) {('- ' + desc) if desc else ''}")
            return "Here are matching tools:\n" + "\n".join(lines)
        except Exception as e:
            logger.error("Jentic search failed: %s", e)
            return f"Search failed: {e}"

    def jentic_execute(self, tool_id: str, params: Dict[str, Any]) -> str:
        if not self._jentic:
            return "Jentic SDK not configured."
        try:
            from jentic.lib.models import ExecutionRequest  # type: ignore
            result = asyncio.run(self._jentic.execute(ExecutionRequest(id=tool_id, inputs=params)))
            if not getattr(result, 'success', False):
                err = getattr(result, 'error', 'Execution failed')
                return f"❌ Execution failed: {err}"
            output = getattr(result, 'output', None)
            if isinstance(output, (dict, list)):
                return json.dumps(output)[:3000]
            return str(output)[:3000]
        except Exception as e:
            logger.error("Jentic execute failed: %s", e)
            return f"Execution error: {e}"

# Example implementation starter for Email
class EmailAgent(BaseCommunicationAgent):
    """
    Email communication agent implementation.
    
    TODO: Complete this implementation for email integration.
    """
    
    def __init__(self):
        super().__init__()
        
        # TODO: Initialize email client (SendGrid, SMTP, etc.)
        # Example for SendGrid:
        # import sendgrid
        # self.sg = sendgrid.SendGridAPIClient(api_key=os.getenv('SENDGRID_API_KEY'))
        pass
    
    def test_connection(self) -> bool:
        """Test email service connection."""
        # TODO: Implement email service test
        return False  # Replace with actual implementation
    
    def send_message(self, recipient: str, message: str, **kwargs) -> Dict[str, Any]:
        """Send email message."""
        # TODO: Implement email sending
        # Consider both HTML and plain text versions
        subject = kwargs.get('subject', 'Message from AI Agent')
        return {'success': False, 'error': 'Not implemented'}
    
    def format_message(self, message: str, message_type: str = "default") -> str:
        """Format message for email (HTML, plain text, etc.)"""
        # TODO: Add email-specific formatting
        # Consider HTML templates for rich formatting
        return message

# Example implementation starter for SMS
class SMSAgent(BaseCommunicationAgent):
    """
    SMS communication agent implementation.
    
    TODO: Complete this implementation for SMS integration.
    """
    
    def __init__(self):
        super().__init__()
        
        # TODO: Initialize SMS client (Twilio, etc.)
        # Example for Twilio:
        # from twilio.rest import Client
        # self.twilio = Client(
        #     os.getenv('TWILIO_ACCOUNT_SID'),
        #     os.getenv('TWILIO_AUTH_TOKEN')
        # )
        pass
    
    def test_connection(self) -> bool:
        """Test SMS service connection."""
        # TODO: Implement SMS service test
        return False  # Replace with actual implementation
    
    def send_message(self, recipient: str, message: str, **kwargs) -> Dict[str, Any]:
        """Send SMS message."""
        # TODO: Implement SMS sending
        # Remember: SMS has character limits (usually 160)
        if len(message) > 160:
            message = message[:157] + "..."
        
        return {'success': False, 'error': 'Not implemented'}
    
    def format_message(self, message: str, message_type: str = "default") -> str:
        """Format message for SMS (short, clear, no special formatting)"""
        # TODO: SMS-specific formatting (very limited)
        # Keep it simple - no emojis, markdown, etc.
        return message

# Factory function to help users get started
def create_agent(platform: str) -> BaseCommunicationAgent:
    """
    Factory function to create agents for different platforms.
    
    Args:
        platform: Platform name ('slack', 'email', 'sms')
    
    Returns:
        BaseCommunicationAgent: Configured agent for the platform
    """
    platform = platform.lower()
    
    if platform == 'slack':
        return SlackAgent()
    elif platform == 'email':
        return EmailAgent()
    elif platform == 'sms':
        return SMSAgent()
    else:
        raise ValueError(f"Unsupported platform: {platform}. Choose from: slack, email, sms")

# Example usage for participants
if __name__ == "__main__":
    print("🚀 Communication Agent Template")
    print("This is a starting template for your implementation.")
    print("\n📋 To get started:")
    print("1. Choose a platform (slack, email, or sms)")
    print("2. Implement the TODO methods in the corresponding class")
    print("3. Test your implementation with test_integration.py")
    print("4. Build your custom features on top of the base functionality")
    print("\n💡 Example:")
    print("   agent = create_agent('slack')")
    print("   # Implement the methods, then:")
    print("   agent.send_message('#general', 'Hello from my agent!')")