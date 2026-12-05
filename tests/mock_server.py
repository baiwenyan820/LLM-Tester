from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class MockServer(ThreadingHTTPServer):
    def __init__(
        self, address: tuple[str, int], *, reasoning_behavior: str | None = None,
        reasoning_metadata: bool = True,
    ) -> None:
        if reasoning_behavior not in (None, "honor", "ignore-off", "ignore-on", "no-usage"):
            raise ValueError("Unknown reasoning behavior.")
        self.reasoning_behavior = reasoning_behavior
        self.reasoning_metadata = reasoning_metadata
        self.request_log: list[dict[str, object]] = []
        super().__init__(address, MockHandler)
        self.daemon_threads = True


class MockHandler(BaseHTTPRequestHandler):
    server: MockServer

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _json(self, status: int, payload: object) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self._json(404, {"error": "Not found."})
            return
        models: list[dict[str, object]] = [{"id": "mock-fast"}, {"id": "mock-slow"}]
        if self.server.reasoning_behavior is not None and self.server.reasoning_metadata:
            models[0]["reasoning"] = {"supported_efforts": ["none", "high"], "mandatory": False}
        self._json(200, {"data": models})

    def do_POST(self) -> None:
        if self.path not in ("/v1/chat/completions", "/v1/responses"):
            self._json(404, {"error": "Not found."})
            return
        if self.headers.get("Authorization") != "Bearer test-key":
            self._json(401, {"error": "Invalid API key."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0:
                raise ValueError("Negative content length.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")
        except (ValueError, UnicodeDecodeError):
            self._json(400, {"error": "Invalid JSON request."})
            return
        self.server.request_log.append(payload)
        model = payload.get("model")
        if model == "mock-fast":
            first_delay, gap_delay = 0.030, 0.015
        elif model == "mock-slow":
            first_delay, gap_delay = 0.200, 0.060
        else:
            self._json(404, {"error": "Unknown model."})
            return
        behavior = self.server.reasoning_behavior
        reasoning_tokens: int | None = None
        if behavior is not None:
            first_delay = gap_delay = 0.0
            fields = payload.get("reasoning")
            if isinstance(fields, dict):
                off = fields.get("effort") == "none" or fields.get("enabled") is False
            else:
                template = payload.get("chat_template_kwargs")
                thinking = payload.get("thinking")
                off = (
                    payload.get("reasoning_effort") == "none"
                    or payload.get("enable_thinking") is False
                    or (isinstance(thinking, dict) and thinking.get("type") == "disabled")
                    or (isinstance(template, dict) and any(value is False for value in template.values()))
                )
            if behavior != "no-usage":
                reasoning_tokens = 8 if behavior == "ignore-off" or (behavior == "honor" and not off) else 0

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            if self.path == "/v1/responses":
                if reasoning_tokens:
                    self._event({"type": "response.reasoning_summary_text.delta", "delta": "Consider the calculation."})
                for index, content in enumerate(("Hello", " world", "!")):
                    time.sleep(first_delay if index == 0 else gap_delay)
                    self._event({"type": "response.output_text.delta", "delta": content})
                usage: dict[str, object] = {"output_tokens": 3}
                if reasoning_tokens is not None:
                    usage["output_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
                self._event({
                    "type": "response.completed",
                    "response": {"status": "completed", "usage": usage},
                })
            else:
                if reasoning_tokens:
                    self._event({"choices": [{"delta": {"reasoning_content": "Consider the calculation."}}]})
                for index, content in enumerate(("Hello", " world", "!")):
                    time.sleep(first_delay if index == 0 else gap_delay)
                    self._event({"choices": [{"delta": {"content": content}}]})
                usage = {"completion_tokens": 3}
                if reasoning_tokens is not None:
                    usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
                self._event({
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": usage,
                })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # A cancelled measurement closes its connection before the final event.
            return

    def _event(self, payload: object) -> None:
        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
        self.wfile.flush()


def start_server(
    *, reasoning_behavior: str | None = None, reasoning_metadata: bool = True,
) -> tuple[MockServer, str]:
    server = MockServer(("127.0.0.1", 0), reasoning_behavior=reasoning_behavior, reasoning_metadata=reasoning_metadata)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve deterministic OpenAI-compatible test streams.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = MockServer(("127.0.0.1", args.port))
    print(f"http://127.0.0.1:{server.server_port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
