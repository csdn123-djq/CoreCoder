"""MCP over Streamable HTTP; calls are never replayed and timeouts are cancelled."""

import http.client
import json
import time
from urllib.parse import urlsplit

from .mcp import CANCEL_TIMEOUT, INIT_TIMEOUT, PROTOCOL_VERSION, MCPClient, MCPError, log

_RESPONSE_LIMIT = 4 * 1024 * 1024
_RESERVED_HEADERS = {"accept", "content-type", "mcp-session-id", "mcp-protocol-version"}


class _Response(http.client.HTTPResponse):
    def __init__(self, sock, *args, **kwargs):
        self._socket = sock
        super().__init__(sock, *args, **kwargs)


class HTTPMCPClient(MCPClient):
    def __init__(self, name: str, url: str, headers: dict | None = None):
        if not isinstance(url, str):
            raise MCPError("MCP url must be a string")
        try:
            self._url = urlsplit(url)
            # ── 去糖：把多行 and/or 链式条件拆成显式分步判断 ──
            scheme_ok = self._url.scheme in {"http", "https"}
            has_hostname = self._url.hostname is not None
            no_username = self._url.username is None
            no_fragment = not self._url.fragment
            if not (scheme_ok and has_hostname and no_username and no_fragment):
                raise ValueError
            _ = self._url.port  # the property validates the port range
        except ValueError as e:
            raise MCPError("MCP url must be an absolute http or https URL with a valid port") from e
        # ── 去糖：把 headers 校验拆成显式循环 + all(isinstance(k,str) and isinstance(v,str) ...) ──
        if headers is not None:
            if not isinstance(headers, dict):
                raise MCPError("MCP headers must map strings to strings")
            for key, value in headers.items():
                if not isinstance(key, str) or not isinstance(value, str):
                    raise MCPError("MCP headers must map strings to strings")
        # ── 去糖：把字典推导 {k: v for k, v in (headers or {}).items() if k.lower() not in _RESERVED_HEADERS} 拆成显式循环 ──
        filtered_headers = {}
        source_headers = headers if headers is not None else {}
        for key, value in source_headers.items():
            if key.lower() not in _RESERVED_HEADERS:
                filtered_headers[key] = value
        self._headers = filtered_headers
        super().__init__(name, "")

    def _start(self):
        log.info("MCP HTTP server %r: connecting to %s://%s%s", self.name, self._url.scheme, self._url.hostname, self._url.path)
        with self._cond:
            self._generation = object()
            self._session_id = None
            self._protocol_version = None
            self._dead = None
        try:
            self._initialize()
        except BaseException:
            log.error("MCP HTTP server %r: startup handshake failed", self.name)
            self.close()
            raise

    def _request(self, method: str, params: dict, timeout: float) -> dict:
        with self._cond:
            if self._dead is not None:
                raise self._dead
            generation = self._generation
            self._next_id += 1
            req_id = self._next_id
        reply = self._post({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}, timeout, generation)
        if "error" in reply:
            raise MCPError(f"MCP server {self.name!r} rejected {method}: {reply['error']}")
        result = reply.get("result", {})
        if method == "initialize":
            version = result.get("protocolVersion")
            if version not in {PROTOCOL_VERSION, "2025-03-26"}:
                log.warning("MCP HTTP server %r: negotiated unsupported protocol %r", self.name, version)
                raise MCPError("MCP server negotiated an unsupported protocol version")
            with self._cond:
                if generation is self._generation:
                    self._protocol_version = version
            log.info("MCP HTTP server %r: handshake negotiated protocol %s", self.name, version)
        return result

    def _notify(self, method: str, params: dict | None = None, timeout: float = INIT_TIMEOUT):
        with self._cond:
            generation = self._generation
        self._post({"jsonrpc": "2.0", "method": method, "params": params or {}}, timeout, generation)

    def _http_headers(self):
        # ── 去糖：把 {**self._headers, "Content-Type": ..., "Accept": ...} 字典解包拆成显式 copy + update ──
        headers = dict(self._headers)
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json, text/event-stream"
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        if self._protocol_version:
            headers["MCP-Protocol-Version"] = self._protocol_version
        return headers

    def _connection(self, timeout):
        connection = http.client.HTTPSConnection if self._url.scheme == "https" else http.client.HTTPConnection
        path = self._url.path or "/"
        if self._url.query:
            path += "?" + self._url.query
        conn = connection(self._url.hostname, self._url.port, timeout=timeout)
        conn.response_class = _Response
        return conn, path

    def _post(self, msg: dict, timeout: float, generation):
        with self._cond:
            if generation is not self._generation or self._dead is not None:
                raise MCPError(f"MCP server {self.name!r} is no longer connected")
            headers = self._http_headers()
        conn, path = self._connection(timeout)
        deadline = time.monotonic() + timeout
        request_sent = False
        try:
            log.debug("MCP HTTP %r -> POST %s %s (timeout %gs)", self.name, msg.get("method"), msg.get("id", "(notification)"), timeout)
            conn.request("POST", path, body=json.dumps(msg).encode("utf-8"), headers=headers)
            request_sent = True
            with conn.getresponse() as response:
                if "id" not in msg and response.status == 202:
                    log.debug("MCP HTTP %r: %s accepted (202)", self.name, msg["method"])
                    return {}
                if response.status != 200:
                    log.warning("MCP HTTP %r: %s -> HTTP %d", self.name, msg.get("method"), response.status)
                    raise MCPError(f"MCP server {self.name!r}: HTTP {response.status}; use /mcp reconnect {self.name}")
                for reply in _messages(response, deadline):
                    if not isinstance(reply, dict):
                        raise MCPError("MCP HTTP response must be a JSON object")
                    # ── 去糖：把多行链式 and/or 条件拆成显式分步判断 ──
                    msg_has_id = "id" in msg
                    reply_id = reply.get("id")
                    reply_id_not_bool = not isinstance(reply_id, bool)
                    reply_id_matches = reply_id == msg["id"]
                    reply_has_result_or_error = ("result" in reply) or ("error" in reply)
                    if not (msg_has_id and reply_id_not_bool and reply_id_matches and reply_has_result_or_error):
                        continue
                    # ── 去糖：把 ("result" in reply) == ("error" in reply) 互斥判断拆成显式 ──
                    has_result = "result" in reply
                    has_error = "error" in reply
                    if reply.get("jsonrpc") != "2.0" or has_result == has_error:
                        raise MCPError("MCP HTTP response has an invalid JSON-RPC result or error")
                    result_or_error = reply.get("result", reply.get("error"))
                    if not isinstance(result_or_error, dict):
                        raise MCPError("MCP HTTP response has an invalid JSON-RPC result or error")
                    with self._cond:
                        if generation is not self._generation:
                            log.debug("MCP HTTP %r: reply from stale generation discarded", self.name)
                            raise MCPError("MCP session changed while the request was in flight")
                        if msg["method"] == "initialize":
                            session = response.getheader("Mcp-Session-Id")
                            if session is not None:
                                # ── 去糖：把 not session or not all("!" <= ch <= "~" for ch in session) 拆成显式循环 ──
                                session_invalid = not session
                                if not session_invalid:
                                    for ch in session:
                                        if not ("!" <= ch <= "~"):
                                            session_invalid = True
                                            break
                                if session_invalid:
                                    log.warning("MCP HTTP server %r: invalid session id from server", self.name)
                                    raise MCPError("MCP HTTP response has an invalid session ID")
                                self._session_id = session
                                log.info("MCP HTTP server %r: session established %s", self.name, session)
                    return reply
                raise MCPError("MCP HTTP response ended without a matching reply")
        except (MCPError, OSError, ValueError, http.client.HTTPException) as e:
            # ── 去糖：把 isinstance(e, TimeoutError) or (isinstance(e, MCPError) and ...) 链式判断拆成显式分步 ──
            is_timeout = isinstance(e, TimeoutError)
            is_mcp_error = isinstance(e, MCPError)
            mcp_error_mentions_timeout = is_mcp_error and ("timed out" in str(e) or "TimeoutError" in str(e))
            timed_out = is_timeout or mcp_error_mentions_timeout
            with self._cond:
                can_cancel = generation is self._generation
            if timed_out and request_sent and can_cancel and "id" in msg and msg["method"] != "initialize":
                reason = f"{msg['method']} timed out after {timeout:g}s"
                log.debug("MCP request %s on %r cancelled: %s", msg["id"], self.name, reason)
                try:
                    self._notify(
                        "notifications/cancelled",
                        {"requestId": msg["id"], "reason": reason},
                        CANCEL_TIMEOUT,
                    )
                except (MCPError, OSError, ValueError, http.client.HTTPException) as cancel_error:
                    log.debug("MCP cancellation on %r was not accepted: %s", self.name, cancel_error)
            # ── 去糖：把 failure = e if isinstance(e, MCPError) else MCPError(...) 三元拆成显式 if/else ──
            if isinstance(e, MCPError):
                failure = e
            else:
                failure = MCPError(f"MCP HTTP transport failed ({type(e).__name__})")
            with self._cond:
                if generation is self._generation:
                    log.warning("MCP HTTP server %r: transport failure marks dead: %s", self.name, failure)
                    self._dead = failure
            if failure is e:
                raise
            raise failure from e
        finally:
            conn.close()

    def close(self):
        log.info("MCP HTTP server %r: closing session %s", self.name, self._session_id)
        with self._cond:
            session, headers = self._session_id, self._http_headers()
            self._generation = object()
            self._session_id = None
            self._protocol_version = None
            self._dead = MCPError(f"MCP server {self.name!r} closed")
        if session is None:
            return
        conn, path = self._connection(INIT_TIMEOUT)
        try:
            conn.request("DELETE", path, headers=headers)
            with conn.getresponse():
                pass  # best effort; servers may refuse termination with 405
            log.debug("MCP HTTP server %r: session termination DELETE sent", self.name)
        except (OSError, ValueError, http.client.HTTPException):
            log.debug("MCP server %r session termination failed", self.name)
        finally:
            conn.close()


def _chunks(response, deadline):
    total = 0
    if response.length is not None and response.length > _RESPONSE_LIMIT:
        raise MCPError("MCP HTTP response exceeds the 4 MiB limit")
    while not response.isclosed():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MCPError("MCP HTTP response timed out")
        response._socket.settimeout(remaining)
        chunk = response.read1(min(65536, _RESPONSE_LIMIT - total + 1))
        if not chunk:
            if response.length:
                raise MCPError("MCP HTTP response body was truncated")
            break
        total += len(chunk)
        if total > _RESPONSE_LIMIT:
            raise MCPError("MCP HTTP response exceeds the 4 MiB limit")
        yield chunk


def _lines(chunks):
    pending, previous_cr, first = b"", False, True
    for chunk in chunks:
        if previous_cr:
            chunk = chunk.removeprefix(b"\n")
        if not chunk:
            previous_cr = False
            continue
        chunk = pending + chunk
        previous_cr = chunk.endswith(b"\r")
        lines = chunk.splitlines(keepends=True)
        # ── 去糖：把 pending = lines.pop() if not lines[-1].endswith(...) else b"" 三元拆成显式 if/else ──
        if not lines[-1].endswith((b"\r", b"\n")):
            pending = lines.pop()
        else:
            pending = b""
        for line in lines:
            if first:
                line = line.removeprefix(b"\xef\xbb\xbf")
                first = False
            yield line.rstrip(b"\r\n")
    if pending:
        # ── 去糖：把 pending.removeprefix(...) if first else pending 三元拆成显式 if/else ──
        if first:
            yield pending.removeprefix(b"\xef\xbb\xbf")
        else:
            yield pending


def _messages(response, deadline):
    content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
    chunks = _chunks(response, deadline)
    if content_type == "application/json":
        yield json.loads(b"".join(chunks))
    elif content_type == "text/event-stream":
        data = []
        for line in _lines(chunks):
            if not line and data:
                yield json.loads(b"\n".join(data))
                data = []
            elif line.startswith(b"data:"):
                data.append(line[5:].removeprefix(b" "))
    else:
        raise MCPError("MCP HTTP response has an unsupported Content-Type")
