#!/usr/bin/env python3
"""
OpenHands CLI Chat Client

A command-line chat interface for interacting with OpenHands agent server
via REST API and WebSocket event streaming.

Usage:
    python openhands_chat.py --host http://192.168.10.12:3000 --api-key YOUR_KEY
    python openhands_chat.py --host http://192.168.10.12:3000 --session-api-key YOUR_KEY

Interactive mode sends prompts line-by-line and streams events in real-time.
"""

import argparse
import asyncio
import json
import sys
import time
import uuid
from collections import defaultdict
from typing import Any, Callable
from urllib.parse import quote, urlparse

import httpx
import websockets


# ── Event type helpers ────────────────────────────────────────────────────────

def _is_message_event(event: dict) -> bool:
    """Check if event is a MessageEvent."""
    return event.get("type") == "message"


def _is_action_event(event: dict) -> bool:
    """Check if event is an ActionEvent."""
    return event.get("type") == "action"


def _is_observation_event(event: dict) -> bool:
    """Check if event is an ObservationEvent."""
    return event.get("type") == "observation"


def _is_state_update_event(event: dict) -> bool:
    """Check if event is a ConversationStateUpdateEvent."""
    return event.get("type") == "state_update"


def _is_error_event(event: dict) -> bool:
    """Check if event is a ConversationErrorEvent."""
    return event.get("type") == "error"


def _is_server_error_event(event: dict) -> bool:
    """Check if event is a ServerErrorEvent."""
    return event.get("type") == "server_error"


# ── Color helpers ─────────────────────────────────────────────────────────────

class Colors:
    """ANSI color codes for terminal output."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"

    # Foreground colors
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"

    # Bright foreground colors
    BRIGHT_BLACK = "\033[90m"
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN = "\033[96m"
    BRIGHT_WHITE = "\033[97m"


def colorize(text: str, color: str) -> str:
    """Wrap text with ANSI color codes."""
    return f"{color}{text}{Colors.RESET}"


# ── LLM Response Aggregator ──────────────────────────────────────────────────

class LLMResponseAggregator:
    """Aggregates LLM responses by llm_response_id.

    LLM responses can arrive in multiple MessageEvent chunks. This class
    groups them by response ID so the complete answer can be displayed
    when the response finishes.
    """

    def __init__(self) -> None:
        self._buffers: dict[str, list[str]] = defaultdict(list)
        self._active: dict[str, bool] = {}
        self._response_count: int = 0

    def on_message_event(self, event: dict) -> None:
        """Process a MessageEvent for LLM aggregation.

        For assistant messages, accumulate content chunks under the
        llm_response_id key. When the response is marked as complete,
        yield the aggregated result.
        """
        if not _is_message_event(event):
            return

        llm_msg = event.get("llm_message", {})
        role = llm_msg.get("role", "")
        response_id = event.get("llm_response_id") or event.get("id", "")

        if role == "assistant":
            if response_id not in self._active:
                self._active[response_id] = False
                self._response_count += 1

            content = self._extract_text_content(event.get("llm_message", {}))
            if content:
                self._buffers[response_id].append(content)

            # Check if this response is complete (no more tool calls pending)
            if event.get("completed", False):
                self._active[response_id] = True
        elif role == "user":
            # User messages don't need aggregation
            pass

    def get_active_responses(self) -> list[tuple[str, str]]:
        """Return list of (response_id, partial_content) for active responses."""
        result = []
        for rid, active in self._active.items():
            if not active:
                content = "".join(self._buffers.get(rid, []))
                if content:
                    result.append((rid, content))
        return result

    def get_completed_responses(self) -> list[tuple[str, str]]:
        """Return list of (response_id, full_content) for completed responses."""
        result = []
        for rid, active in self._active.items():
            if active:
                content = "".join(self._buffers.get(rid, []))
                if content:
                    result.append((rid, content))
        return result

    def clear_completed(self) -> None:
        """Remove completed responses from the buffer."""
        for rid in list(self._active.keys()):
            if self._active.get(rid, False):
                self._active[rid] = False
                self._buffers.pop(rid, None)

    @staticmethod
    def _extract_text_content(llm_message: dict) -> str:
        """Extract text content from an llm_message dict."""
        content = llm_message.get("content", [])
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text", "")
                    if text:
                        parts.append(text)
            return " ".join(parts)
        return ""


# ── Event Formatter ──────────────────────────────────────────────────────────

class EventFormatter:
    """Formats OpenHands events for terminal display."""

    @staticmethod
    def format_event(event: dict) -> str:
        """Format an event for display."""
        event_type = event.get("type", "unknown")
        source = event.get("source", "")
        timestamp = event.get("timestamp", "")

        if _is_message_event(event):
            return EventFormatter._format_message_event(event)
        elif _is_action_event(event):
            return EventFormatter._format_action_event(event)
        elif _is_observation_event(event):
            return EventFormatter._format_observation_event(event)
        elif _is_state_update_event(event):
            return EventFormatter._format_state_update_event(event)
        elif _is_error_event(event):
            return EventFormatter._format_error_event(event)
        elif _is_server_error_event(event):
            return EventFormatter._format_server_error_event(event)
        else:
            return EventFormatter._format_generic_event(event, event_type, source)

    @staticmethod
    def _format_message_event(event: dict) -> str:
        """Format a MessageEvent."""
        llm_msg = event.get("llm_message", {})
        role = llm_msg.get("role", "")
        source = event.get("source", "")

        if role == "assistant" and source == "agent":
            content = EventFormatter._extract_text_content(llm_msg)
            rid = event.get("llm_response_id", "")
            header = colorize(f"[AGENT RESPONSE] {rid[:8] if rid else ''}", Colors.GREEN)
            return f"{header}\n{content}\n"
        elif role == "user":
            content = EventFormatter._extract_text_content(llm_msg)
            header = colorize("[USER]", Colors.CYAN)
            return f"{header}: {content}"
        else:
            content = EventFormatter._extract_text_content(llm_msg)
            return f"[MESSAGE {role}] {content}"

    @staticmethod
    def _format_action_event(event: dict) -> str:
        """Format an ActionEvent."""
        tool_name = event.get("tool_name", "")
        summary = event.get("summary", "")
        thought = event.get("thought", [])
        thought_text = ""
        if isinstance(thought, list):
            thought_text = " ".join(
                t.get("text", "") if isinstance(t, dict) else str(t)
                for t in thought
            )
        elif isinstance(thought, str):
            thought_text = thought

        header = colorize(f"[ACTION] {tool_name}", Colors.YELLOW)
        lines = [header]
        if summary:
            lines.append(f"  Summary: {summary}")
        if thought_text:
            lines.append(f"  Thought: {thought_text[:200]}")
        return "\n".join(lines)

    @staticmethod
    def _format_observation_event(event: dict) -> str:
        """Format an ObservationEvent."""
        tool_name = event.get("tool_name", "")
        observation = event.get("observation", "")
        content = ""
        if isinstance(observation, str):
            content = observation[:300]
        elif isinstance(observation, dict):
            content = json.dumps(observation, indent=2)[:300]

        header = colorize(f"[OBSERVATION] {tool_name}", Colors.DIM)
        if content:
            return f"{header}\n{content}\n"
        return header

    @staticmethod
    def _format_state_update_event(event: dict) -> str:
        """Format a ConversationStateUpdateEvent."""
        key = event.get("key", "")
        value = event.get("value", {})

        if key == "execution_status":
            status = value if isinstance(value, str) else value.get("status", "")
            return colorize(f"[STATUS] {status}", Colors.BRIGHT_BLACK)
        elif key == "stats":
            stats = value if isinstance(value, dict) else {}
            cost = stats.get("accumulated_cost", "N/A")
            return colorize(f"[STATS] cost=${cost:.4f}" if cost != "N/A" else "[STATS] no cost data", Colors.BRIGHT_BLACK)
        elif key == "full_state":
            return colorize("[STATE] full state update", Colors.BRIGHT_BLACK)
        else:
            return colorize(f"[STATE] key={key}", Colors.BRIGHT_BLACK)

    @staticmethod
    def _format_error_event(event: dict) -> str:
        """Format a ConversationErrorEvent."""
        code = event.get("code", "unknown")
        detail = event.get("detail", "")
        return colorize(f"[ERROR] {code}: {detail}", Colors.RED)

    @staticmethod
    def _format_server_error_event(event: dict) -> str:
        """Format a ServerErrorEvent."""
        code = event.get("code", "unknown")
        detail = event.get("detail", "")
        return colorize(f"[SERVER ERROR] {code}: {detail}", Colors.BRIGHT_RED)

    @staticmethod
    def _format_generic_event(event: dict, event_type: str, source: str) -> str:
        """Format an unrecognized event type."""
        return colorize(f"[{event_type.upper()}] source={source}", Colors.BRIGHT_BLACK)

    @staticmethod
    def _extract_text_content(llm_message: dict) -> str:
        """Extract text content from an llm_message dict."""
        content = llm_message.get("content", [])
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text", "")
                    if text:
                        parts.append(text)
            return " ".join(parts)
        return ""


# ── WebSocket Client ─────────────────────────────────────────────────────────

class WebSocketClient:
    """WebSocket client with exponential backoff reconnect."""

    def __init__(
        self,
        ws_url: str,
        api_key: str | None = None,
        on_event: Callable[[dict], None] | None = None,
        max_retries: int = 10,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
    ) -> None:
        self.ws_url = ws_url
        self.api_key = api_key
        self.on_event = on_event
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._running = False

    def connect(self) -> None:
        """Synchronously connect and listen for events."""
        self._running = True
        delay = self.base_delay

        while self._running:
            try:
                self._do_connect()
                delay = self.base_delay  # Reset delay on successful connect
            except websockets.exceptions.ConnectionClosed as e:
                print(colorize(f"\n[WS] Connection closed: {e.reason}", Colors.YELLOW))
                if not self._should_reconnect():
                    break
            except ConnectionRefusedError as e:
                print(colorize(f"\n[WS] Connection refused: {e}", Colors.RED))
                if not self._should_reconnect():
                    break
            except OSError as e:
                print(colorize(f"\n[WS] Connection error: {e}", Colors.RED))
                if not self._should_reconnect():
                    break
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(colorize(f"\n[WS] Unexpected error: {e}", Colors.RED))
                if not self._should_reconnect():
                    break

            if self._running:
                print(colorize(
                    f"[WS] Reconnecting in {delay:.1f}s (attempt {self.max_retries - delay + self.base_delay:.0f}/{self.max_retries})...",
                    Colors.DIM
                ))
                time.sleep(delay)
                delay = min(delay * 2, self.max_delay)

    async def _do_connect(self) -> None:
        """Internal method to establish WebSocket connection."""
        headers = {}
        if self.api_key:
            headers["X-Session-API-Key"] = self.api_key

        async with websockets.connect(
            self.ws_url,
            additional_headers=headers,
            close_timeout=5,
        ) as ws:
            print(colorize("[WS] Connected", Colors.GREEN))

            # Send first-message auth if API key provided
            if self.api_key:
                auth_msg = json.dumps({"type": "auth", "session_api_key": self.api_key})
                await ws.send(auth_msg)

            # Listen for events
            async for message in ws:
                if not self._running:
                    break
                try:
                    event = json.loads(message)
                    if self.on_event:
                        self.on_event(event)
                except json.JSONDecodeError as e:
                    print(colorize(f"\n[WS] JSON parse error: {e}", Colors.RED))
                except Exception as e:
                    print(colorize(f"\n[WS] Event processing error: {e}", Colors.RED))

    def stop(self) -> None:
        """Signal the client to stop reconnecting."""
        self._running = False

    def _should_reconnect(self) -> bool:
        """Determine if we should attempt to reconnect."""
        return self._running  # Controlled by stop()


# ── Async WebSocket Client ───────────────────────────────────────────────────

class AsyncWebSocketClient:
    """Async WebSocket client with exponential backoff reconnect."""

    def __init__(
        self,
        ws_url: str,
        api_key: str | None = None,
        on_event: Callable[[dict], None] | None = None,
        max_retries: int = 10,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
    ) -> None:
        self.ws_url = ws_url
        self.api_key = api_key
        self.on_event = on_event
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._running = False

    async def connect(self) -> None:
        """Asynchronously connect and listen for events."""
        self._running = True
        delay = self.base_delay
        attempt = 0

        while self._running and attempt < self.max_retries:
            try:
                attempt += 1
                await self._do_connect()
                delay = self.base_delay  # Reset delay on successful connect
            except websockets.exceptions.ConnectionClosed as e:
                print(colorize(f"\n[WS] Connection closed: {e.reason}", Colors.YELLOW))
            except ConnectionRefusedError as e:
                print(colorize(f"\n[WS] Connection refused: {e}", Colors.RED))
            except OSError as e:
                print(colorize(f"\n[WS] Connection error: {e}", Colors.RED))
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(colorize(f"\n[WS] Unexpected error: {e}", Colors.RED))

            if self._running and attempt < self.max_retries:
                print(colorize(
                    f"[WS] Reconnecting in {delay:.1f}s (attempt {attempt}/{self.max_retries})...",
                    Colors.DIM
                ))
                await asyncio.sleep(delay)
                delay = min(delay * 2, self.max_delay)

        if not self._running:
            print(colorize("[WS] Stopped by user", Colors.DIM))
        else:
            print(colorize(f"\n[WS] Max retries ({self.max_retries}) reached. Stopping.", Colors.RED))

    async def _do_connect(self) -> None:
        """Internal method to establish WebSocket connection."""
        headers = {}
        if self.api_key:
            headers["X-Session-API-Key"] = self.api_key

        async with websockets.connect(
            self.ws_url,
            additional_headers=headers,
            close_timeout=5,
        ) as ws:
            print(colorize("[WS] Connected", Colors.GREEN))

            # Send first-message auth if API key provided
            if self.api_key:
                auth_msg = json.dumps({"type": "auth", "session_api_key": self.api_key})
                await ws.send(auth_msg)

            # Listen for events
            async for message in ws:
                if not self._running:
                    break
                try:
                    event = json.loads(message)
                    if self.on_event:
                        await self.on_event(event)
                except json.JSONDecodeError as e:
                    print(colorize(f"\n[WS] JSON parse error: {e}", Colors.RED))
                except Exception as e:
                    print(colorize(f"\n[WS] Event processing error: {e}", Colors.RED))

    def stop(self) -> None:
        """Signal the client to stop reconnecting."""
        self._running = False


# ── REST API Client ───────────────────────────────────────────────────────────

class RESTClient:
    """HTTP client for OpenHands REST API interactions."""

    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client: httpx.Client | None = None

    def _get_headers(self) -> dict[str, str]:
        """Get request headers with API key if configured."""
        headers = {}
        if self.api_key:
            headers["X-Session-API-Key"] = self.api_key
        return headers

    def create_conversation(
        self,
        initial_prompt: str | None = None,
        llm_model: str | None = None,
    ) -> dict[str, Any] | None:
        """Create a new conversation via REST API.

        Returns the conversation info dict or None on failure.
        """
        with httpx.Client(timeout=60.0) as client:
            payload: dict[str, Any] = {}
            if initial_prompt:
                payload["initial_message"] = {
                    "role": "user",
                    "content": [{"type": "text", "text": initial_prompt}],
                }
            if llm_model:
                payload["llm_model"] = llm_model

            try:
                resp = client.post(
                    f"{self.base_url}/api/v1/app-conversations",
                    json=payload,
                    headers=self._get_headers(),
                    timeout=60.0,
                )
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPStatusError as e:
                print(colorize(
                    f"[API] Failed to create conversation: {e.response.status_code} - {e.response.text[:200]}",
                    Colors.RED
                ))
                return None
            except httpx.RequestError as e:
                print(colorize(f"[API] Connection error: {e}", Colors.RED))
                return None

    def send_message(
        self,
        conversation_id: str,
        message: str,
        run: bool = True,
    ) -> bool:
        """Send a message to an existing conversation via REST API.

        Returns True on success, False on failure.
        """
        with httpx.Client(timeout=30.0) as client:
            payload = {
                "role": "user",
                "content": [{"type": "text", "text": message}],
                "run": run,
            }

            try:
                resp = client.post(
                    f"{self.base_url}/api/v1/app-conversations/{conversation_id}/send-message",
                    json=payload,
                    headers=self._get_headers(),
                    timeout=30.0,
                )
                if resp.status_code == 404:
                    # Try legacy endpoint
                    resp = client.post(
                        f"{self.base_url}/api/conversations/{conversation_id}/events",
                        json=payload,
                        headers=self._get_headers(),
                        timeout=30.0,
                    )
                resp.raise_for_status()
                return True
            except httpx.HTTPStatusError as e:
                print(colorize(
                    f"[API] Failed to send message: {e.response.status_code} - {e.response.text[:200]}",
                    Colors.RED
                ))
                return False
            except httpx.RequestError as e:
                print(colorize(f"[API] Connection error: {e}", Colors.RED))
                return False

    def get_conversation_info(self, conversation_id: str) -> dict[str, Any] | None:
        """Get conversation info from REST API."""
        with httpx.Client(timeout=10.0) as client:
            try:
                resp = client.get(
                    f"{self.base_url}/api/v1/app-conversations/{conversation_id}",
                    headers=self._get_headers(),
                    timeout=10.0,
                )
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPStatusError as e:
                print(colorize(
                    f"[API] Failed to get conversation info: {e.response.status_code}",
                    Colors.RED
                ))
                return None
            except httpx.RequestError as e:
                print(colorize(f"[API] Connection error: {e}", Colors.RED))
                return None


# ── Chat Session ──────────────────────────────────────────────────────────────

class ChatSession:
    """Manages a chat session with OpenHands agent."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        conversation_id: str | None = None,
        agent_server_url: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.conversation_id = conversation_id
        self.agent_server_url = agent_server_url
        self.rest_client = RESTClient(base_url, api_key)
        self.aggregator = LLMResponseAggregator()
        self.formatter = EventFormatter()
        self._running = False

    def _build_ws_url(self) -> str:
        """Build WebSocket URL from conversation info."""
        if not self.conversation_id:
            return ""

        # Determine the agent server URL to use for WebSocket
        ws_base = self.agent_server_url or self.base_url

        # Extract scheme and host
        parsed = urlparse(ws_base)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        netloc = parsed.netloc
        path_prefix = parsed.path.rstrip("/")

        ws_url = f"{ws_scheme}://{netloc}{path_prefix}/sockets/events/{self.conversation_id}"

        # Add API key as query parameter
        if self.api_key:
            ws_url += f"?session_api_key={quote(self.api_key, safe='')}"

        return ws_url

    def _on_event(self, event: dict) -> None:
        """Handle incoming WebSocket event."""
        # Update LLM response aggregator
        self.aggregator.on_message_event(event)

        # Format and display the event
        formatted = self.formatter.format_event(event)
        if formatted:
            print(formatted)

        # Check for completed responses
        completed = self.aggregator.get_completed_responses()
        if completed:
            for rid, content in completed:
                print(colorize(f"\n[RESPONSE COMPLETE] {rid[:8]}", Colors.GREEN))
                print(content)
                print()
            self.aggregator.clear_completed()

    async def _on_event_async(self, event: dict) -> None:
        """Async wrapper for event handler."""
        self._on_event(event)

    def start(self, initial_prompt: str | None = None) -> None:
        """Start the chat session.

        If initial_prompt is provided, send it as the first message.
        Enters interactive mode afterwards.
        """
        # Create conversation if needed
        if not self.conversation_id:
            print(colorize("Creating new conversation...", Colors.DIM))
            result = self.rest_client.create_conversation(initial_prompt=initial_prompt)
            if result:
                self.conversation_id = str(result.get("id", result.get("app_conversation_id", "")))
                self.agent_server_url = result.get("agent_server_url")
                print(colorize(f"Conversation created: {self.conversation_id}", Colors.GREEN))
            else:
                print(colorize("Failed to create conversation. Exiting.", Colors.RED))
                sys.exit(1)

        # Start WebSocket connection
        ws_url = self._build_ws_url()
        if not ws_url:
            print(colorize("Cannot build WebSocket URL. Exiting.", Colors.RED))
            sys.exit(1)

        print(colorize(f"Connecting to: {ws_url}", Colors.DIM))

        # Start WebSocket in background thread
        ws_client = WebSocketClient(
            ws_url=ws_url,
            api_key=self.api_key,
            on_event=self._on_event,
        )

        import threading
        ws_thread = threading.Thread(target=ws_client.connect, daemon=True)
        ws_thread.start()

        self._running = True
        print(colorize("\nOpenHands Chat CLI", Colors.BOLD))
        print(colorize("Type your messages. Use 'quit' or 'exit' to stop.", Colors.DIM))
        print(colorize("Use 'status' to check conversation status.", Colors.DIM))
        print()

        try:
            self._interactive_loop(ws_client)
        except KeyboardInterrupt:
            pass
        finally:
            self._running = False
            ws_client.stop()
            ws_thread.join(timeout=5)

    def _interactive_loop(self, ws_client: WebSocketClient) -> None:
        """Run the interactive input loop."""
        while self._running:
            try:
                prompt = input(colorize("\n> ", Colors.CYAN))
            except (EOFError, KeyboardInterrupt):
                break

            prompt = prompt.strip()
            if not prompt:
                continue

            if prompt.lower() in ("quit", "exit", "q"):
                print(colorize("Goodbye!", Colors.DIM))
                break
            elif prompt.lower() == "status":
                self._check_status()
            elif prompt.lower() == "help":
                self._show_help()
            else:
                # Send message via REST API
                success = self.rest_client.send_message(
                    self.conversation_id, prompt, run=True
                )
                if not success:
                    print(colorize("Failed to send message.", Colors.RED))

    def _check_status(self) -> None:
        """Check and display conversation status."""
        if not self.conversation_id:
            print("No active conversation.")
            return

        info = self.rest_client.get_conversation_info(self.conversation_id)
        if info:
            status = info.get("execution_status", "unknown")
            print(colorize(f"Conversation status: {status}", Colors.GREEN))
        else:
            print(colorize("Could not retrieve conversation status.", Colors.RED))

    def _show_help(self) -> None:
        """Show available commands."""
        help_text = """
Available commands:
  <message>     Send a message to the agent
  status        Check conversation execution status
  help          Show this help message
  quit/exit/q   Exit the chat

Tips:
  - Events stream in real-time via WebSocket
  - LLM responses are aggregated and displayed when complete
  - The agent server URL is used for WebSocket connection
"""
        print(colorize(help_text, Colors.DIM))


# ── Async Chat Session ────────────────────────────────────────────────────────

class AsyncChatSession:
    """Async chat session with OpenHands agent."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        conversation_id: str | None = None,
        agent_server_url: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.conversation_id = conversation_id
        self.agent_server_url = agent_server_url
        self.rest_client = RESTClient(base_url, api_key)
        self.aggregator = LLMResponseAggregator()
        self.formatter = EventFormatter()
        self._running = False

    def _build_ws_url(self) -> str:
        """Build WebSocket URL from conversation info."""
        if not self.conversation_id:
            return ""

        ws_base = self.agent_server_url or self.base_url
        parsed = urlparse(ws_base)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        netloc = parsed.netloc
        path_prefix = parsed.path.rstrip("/")

        ws_url = f"{ws_scheme}://{netloc}{path_prefix}/sockets/events/{self.conversation_id}"

        if self.api_key:
            ws_url += f"?session_api_key={quote(self.api_key, safe='')}"

        return ws_url

    async def _on_event(self, event: dict) -> None:
        """Handle incoming WebSocket event."""
        self.aggregator.on_message_event(event)
        formatted = self.formatter.format_event(event)
        if formatted:
            print(formatted, flush=True)

        completed = self.aggregator.get_completed_responses()
        if completed:
            for rid, content in completed:
                print(colorize(f"\n[RESPONSE COMPLETE] {rid[:8]}", Colors.GREEN), flush=True)
                print(content, flush=True)
                print(flush=True)
            self.aggregator.clear_completed()

    async def start(self, initial_prompt: str | None = None) -> None:
        """Start the async chat session."""
        if not self.conversation_id:
            print(colorize("Creating new conversation...", Colors.DIM))
            result = self.rest_client.create_conversation(initial_prompt=initial_prompt)
            if result:
                self.conversation_id = str(result.get("id", result.get("app_conversation_id", "")))
                self.agent_server_url = result.get("agent_server_url")
                print(colorize(f"Conversation created: {self.conversation_id}", Colors.GREEN))
            else:
                print(colorize("Failed to create conversation. Exiting.", Colors.RED))
                sys.exit(1)

        ws_url = self._build_ws_url()
        if not ws_url:
            print(colorize("Cannot build WebSocket URL. Exiting.", Colors.RED))
            sys.exit(1)

        print(colorize(f"Connecting to: {ws_url}", Colors.DIM))

        ws_client = AsyncWebSocketClient(
            ws_url=ws_url,
            api_key=self.api_key,
            on_event=self._on_event,
        )

        self._running = True

        # Run WebSocket and input loop concurrently
        ws_task = asyncio.create_task(ws_client.connect())

        print(colorize("\nOpenHands Chat CLI (async)", Colors.BOLD))
        print(colorize("Type your messages. Use 'quit' or 'exit' to stop.", Colors.DIM))
        print(colorize("Use 'status' to check conversation status.", Colors.DIM))
        print()

        try:
            await self._interactive_loop_async(ws_client)
        except KeyboardInterrupt:
            pass
        finally:
            self._running = False
            ws_client.stop()
            ws_task.cancel()
            try:
                await ws_task
            except asyncio.CancelledError:
                pass

    async def _interactive_loop_async(self, ws_client: AsyncWebSocketClient) -> None:
        """Run the async interactive input loop."""
        loop = asyncio.get_event_loop()

        async def read_input() -> str:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, lambda: input(colorize("\n> ", Colors.CYAN)))

        while self._running:
            try:
                prompt = await read_input()
            except (EOFError, KeyboardInterrupt):
                break

            prompt = prompt.strip()
            if not prompt:
                continue

            if prompt.lower() in ("quit", "exit", "q"):
                print(colorize("Goodbye!", Colors.DIM))
                break
            elif prompt.lower() == "status":
                await self._check_status_async()
            elif prompt.lower() == "help":
                self._show_help()
            else:
                # Send message via REST API
                success = self.rest_client.send_message(
                    self.conversation_id, prompt, run=True
                )
                if not success:
                    print(colorize("Failed to send message.", Colors.RED))

    async def _check_status_async(self) -> None:
        """Check and display conversation status."""
        if not self.conversation_id:
            print("No active conversation.")
            return

        info = self.rest_client.get_conversation_info(self.conversation_id)
        if info:
            status = info.get("execution_status", "unknown")
            print(colorize(f"Conversation status: {status}", Colors.GREEN))
        else:
            print(colorize("Could not retrieve conversation status.", Colors.RED))

    def _show_help(self) -> None:
        """Show available commands."""
        help_text = """
Available commands:
  <message>     Send a message to the agent
  status        Check conversation execution status
  help          Show this help message
  quit/exit/q   Exit the chat

Tips:
  - Events stream in real-time via WebSocket
  - LLM responses are aggregated and displayed when complete
  - The agent server URL is used for WebSocket connection
"""
        print(colorize(help_text, Colors.DIM))


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="OpenHands CLI Chat Client - Interactive chat with OpenHands agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create new conversation and chat interactively:
  python openhands_chat.py --host http://192.168.10.12:3000 --api-key YOUR_KEY

  # Start with an initial prompt:
  python openhands_chat.py --host http://192.168.10.12:3000 --api-key YOUR_KEY \\
      --prompt "Hello, who are you?"

  # Connect to existing conversation:
  python openhands_chat.py --host http://192.168.10.12:3000 --api-key YOUR_KEY \\
      --conversation-id abc123

  # Use legacy session_api_key query param auth:
  python openhands_chat.py --host http://192.168.10.12:3000 --session-api-key YOUR_KEY
        """,
    )

    parser.add_argument(
        "--host",
        default="http://192.168.10.12:3000",
        help="OpenHands host URL (default: http://192.168.10.12:3000)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Session API key for authentication (recommended)",
    )
    parser.add_argument(
        "--session-api-key",
        default=None,
        help="Legacy session API key (deprecated, same as --api-key)",
    )
    parser.add_argument(
        "--conversation-id",
        default=None,
        help="Existing conversation ID to connect to",
    )
    parser.add_argument(
        "--agent-server-url",
        default=None,
        help="Agent server URL for WebSocket connection (auto-detected if not provided)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Initial prompt to send on conversation creation",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="LLM model to use for new conversations",
    )
    parser.add_argument(
        "--async",
        dest="use_async",
        action="store_true",
        default=False,
        help="Use async WebSocket client (experimental)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=10,
        help="Maximum reconnection attempts (default: 10)",
    )
    parser.add_argument(
        "--base-delay",
        type=float,
        default=1.0,
        help="Base delay for exponential backoff in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--max-delay",
        type=float,
        default=60.0,
        help="Maximum delay for exponential backoff in seconds (default: 60.0)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose output",
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    # Resolve API key
    api_key = args.api_key or args.session_api_key

    if args.use_async:
        session = AsyncChatSession(
            base_url=args.host,
            api_key=api_key,
            conversation_id=args.conversation_id,
            agent_server_url=args.agent_server_url,
        )
        asyncio.run(session.start(initial_prompt=args.prompt))
    else:
        session = ChatSession(
            base_url=args.host,
            api_key=api_key,
            conversation_id=args.conversation_id,
            agent_server_url=args.agent_server_url,
        )
        session.start(initial_prompt=args.prompt)


if __name__ == "__main__":
    main()
