from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class MockServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int]) -> None:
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
        model = payload.get("model")
        if model == "mock-fast":
            first_delay, gap_delay = 0.030, 0.015
        elif model == "mock-slow":
            first_delay, gap_delay = 0.200, 0.060
        else:
            self._json(404, {"error": "Unknown model."})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            if self.path == "/v1/responses":
                for index, content in enumerate(("Hello", " world", "!")):
                    time.sleep(first_delay if index == 0 else gap_delay)
                    self._event({"type": "response.output_text.delta", "delta": content})
                usage: dict[str, object] = {"output_tokens": 3}
                self._event({
                    "type": "response.completed",
                    "response": {"status": "completed", "usage": usage},
                })
            else:
                for index, content in enumerate(("Hello", " world", "!")):
                    time.sleep(first_delay if index == 0 else gap_delay)
                    self._event({"choices": [{"delta": {"content": content}}]})
                usage = {"completion_tokens": 3}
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


def start_server() -> tuple[MockServer, str]:
    server = MockServer(("127.0.0.1", 0))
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
