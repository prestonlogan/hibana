"""The data-parallel front (`hibana serve <target> --dp N`): one HTTP endpoint over N single-Spark servers.

Each request goes to one backend whole; its response is piped back byte for byte (streams included). Routing keeps a
conversation where its prompt is cached: a chat or Messages request is keyed by its conversation so far (the hash of
its messages, tools and system prompt), a completion by its prompt in 2,048-character steps, and the request goes to
the backend that last served the longest key it matches, unless that backend has more than `slack` requests in flight
beyond the least loaded one; otherwise, and for anything new, to the least loaded. `/health` answers for every
backend; `/get_server_info` is the first backend's with each backend's under `data_parallel`. Standard library only:
no client library is a runtime dependency.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from collections import OrderedDict

PROMPT_STEP = 2048  # characters of a completion prompt per affinity key
MAX_KEYS = 1 << 16  # affinity entries kept (least recently used dropped)
CHAT_PATHS = ("/v1/chat/completions", "/v1/messages")


def _digest(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, separators=(",", ":"), default=str).encode())
    return h.hexdigest()


def affinity_keys(path: str, body: dict) -> tuple[list[str], list[str]]:
    """(the keys `body` is looked up by, longest prefix first; the keys it leaves for later requests to find).

    A chat or Messages request: one key per prefix of its messages (seeded with its tools and system prompt), so a
    later turn finds the backend that served this one. It leaves every prefix but its first message's, so a system
    prompt shared by unrelated conversations does not draw them all to one backend. A completion: its prompt cut at
    every multiple of PROMPT_STEP characters and whole, so a longer prompt that extends it finds it."""
    if path in CHAT_PATHS:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return [], []
        keys, h = [], _digest(body.get("tools"), body.get("system"))  # rendered ahead of the conversation
        for m in messages:
            h = _digest(h, m)
            keys.append(h)
        keys.reverse()
        return keys, keys[:-1] or keys
    prompt = body.get("prompt", body.get("text", body.get("input_ids")))
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], (list, str)):
        prompt = prompt[0]  # a batch: the first prompt decides
    if isinstance(prompt, list):  # token ids
        prompt = ",".join(map(str, prompt))
    if not isinstance(prompt, str) or not prompt:
        return [], []
    ends = sorted({len(prompt), *range(PROMPT_STEP, len(prompt), PROMPT_STEP)}, reverse=True)
    keys = [_digest(prompt[:end]) for end in ends]
    return keys, keys


class Policy:
    """Which backend serves a request: its affinity, unless that backend is too far ahead of the least loaded."""

    def __init__(self, size: int, slack: int = 2):
        self.inflight = [0] * size
        self.healthy = [True] * size
        self.slack = slack
        self.owner: OrderedDict[str, int] = OrderedDict()

    def choose(self, keys: list[str]) -> int:
        live = [i for i, ok in enumerate(self.healthy) if ok] or list(range(len(self.healthy)))
        least = min(live, key=lambda i: (self.inflight[i], i))
        for k in keys:  # longest match first; a later turn's earlier messages are an earlier request's whole
            i = self.owner.get(k)
            if i is not None and self.healthy[i]:
                return i if self.inflight[i] <= self.inflight[least] + self.slack else least
        return least

    def remember(self, keys: list[str], backend: int) -> None:
        for k in keys:
            self.owner[k] = backend
            self.owner.move_to_end(k)
        while len(self.owner) > MAX_KEYS:
            self.owner.popitem(last=False)


async def _read_head(reader: asyncio.StreamReader) -> bytes | None:
    try:
        return await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
        return None


def _parse_head(head: bytes) -> tuple[str, str, list[tuple[str, str]]]:
    lines = head.decode("latin-1").split("\r\n")
    method, target, _ = lines[0].split(" ", 2)
    headers = [tuple(x.strip() for x in line.split(":", 1)) for line in lines[1:] if ":" in line]
    return method, target, headers


async def _read_body(reader: asyncio.StreamReader, headers: list[tuple[str, str]]) -> bytes:
    h = {k.lower(): v for k, v in headers}
    if "content-length" in h:
        return await reader.readexactly(int(h["content-length"]))
    if h.get("transfer-encoding", "").lower() == "chunked":
        body = b""
        while True:
            size = int((await reader.readuntil(b"\r\n")).split(b";")[0], 16)
            chunk = await reader.readexactly(size + 2)
            if size == 0:
                return body
            body += chunk[:-2]
    return b""


def _response(status: str, body: bytes, kind: str = "application/json") -> bytes:
    return (f"HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
            .encode() + body)


class Router:
    """`backends`: (host, port) of each single-Spark server, in rank order."""

    def __init__(self, backends: list[tuple[str, int]], slack: int = 2, log=print):
        self.backends, self.log = backends, log
        self.policy = Policy(len(backends), slack)

    async def _request(self, i: int, method: str, path: str, body: bytes = b"", timeout: float = 5.0) -> tuple[int, bytes] | None:
        """A short HTTP request to backend i: (status, body), or None when it does not answer."""
        host, port = self.backends[i]
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
            head_lines = [f"{method} {path} HTTP/1.1", f"Host: {host}:{port}", "Connection: close"]
            if body or method == "POST":
                head_lines.append(f"Content-Length: {len(body)}")
            writer.write(("\r\n".join(head_lines) + "\r\n\r\n").encode() + body)
            await writer.drain()
            raw = await asyncio.wait_for(reader.read(), timeout)
            writer.close()
            head, _, resp_body = raw.partition(b"\r\n\r\n")
            return int(head.split(b" ", 2)[1]), resp_body
        except (OSError, asyncio.TimeoutError, ValueError, IndexError):
            return None

    async def check(self) -> list[bool]:
        """Each backend's /health now (and the policy's view of it)."""
        answers = await asyncio.gather(*(self._request(i, "GET", "/health") for i in range(len(self.backends))))
        self.policy.healthy = [a is not None and a[0] == 200 for a in answers]
        return self.policy.healthy

    async def _server_info(self) -> bytes:
        answers = await asyncio.gather(*(self._request(i, "GET", "/get_server_info") for i in range(len(self.backends))))
        infos = []
        for a in answers:
            try:
                infos.append(json.loads(a[1]) if a and a[0] == 200 else None)
            except ValueError:
                infos.append(None)
        first = next((x for x in infos if isinstance(x, dict)), {})
        return json.dumps({**first, "data_parallel": {"size": len(self.backends), "backends": infos}}).encode()

    async def _flush_all(self, body: bytes) -> tuple[bool, list[bool]]:
        answers = await asyncio.gather(*(self._request(i, "POST", "/flush_cache", body, timeout=30.0) for i in range(len(self.backends))))
        ok = [a is not None and a[0] == 200 for a in answers]
        return any(ok) and all(ok), ok

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await _read_head(reader)
            if head is None:
                return
            method, target, headers = _parse_head(head)
            body = await _read_body(reader, headers)
            path = target.split("?", 1)[0]
            if path == "/health":
                ok = await self.check()
                writer.write(_response("200 OK" if all(ok) else "503 Service Unavailable",
                                       json.dumps({"backends": ok}).encode()))
                return
            if path == "/get_server_info":
                writer.write(_response("200 OK", await self._server_info()))
                return
            if path == "/flush_cache" and method == "POST":
                all_ok, ok = await self._flush_all(body)
                writer.write(_response("200 OK" if all_ok else "503 Service Unavailable",
                                       json.dumps({"backends": ok}).encode()))
                return
            try:
                keys = affinity_keys(path, json.loads(body)) if body and method == "POST" else ([], [])
            except ValueError:
                keys = ([], [])
            await self._forward(method, target, headers, body, keys, writer)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            try:
                await writer.drain()
                writer.close()
            except ConnectionError:
                pass

    async def _forward(self, method, target, headers, body, keys, writer) -> None:
        lookup, leave = keys
        tried: set[int] = set()
        while len(tried) < len(self.backends):
            i = self.policy.choose(lookup)
            if i in tried:  # the policy's pick failed already: the least loaded untried one
                i = min((j for j in range(len(self.backends)) if j not in tried), key=lambda j: self.policy.inflight[j])
            tried.add(i)
            host, port = self.backends[i]
            # counted before the first await: requests arriving together see each other's choices
            self.policy.inflight[i] += 1
            try:
                up_reader, up_writer = await asyncio.open_connection(host, port)
            except OSError:
                self.policy.inflight[i] -= 1
                self.policy.healthy[i] = False
                self.log(f"data parallel: backend {i} ({host}:{port}) does not answer; routing around it")
                continue
            try:
                drop = {"host", "connection", "content-length", "transfer-encoding", "keep-alive"}
                lines = [f"{method} {target} HTTP/1.1", f"Host: {host}:{port}", "Connection: close",
                         f"Content-Length: {len(body)}"] + [f"{k}: {v}" for k, v in headers if k.lower() not in drop]
                try:
                    up_writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body)
                    await up_writer.drain()
                    resp_head = await _read_head(up_reader)
                except OSError:
                    resp_head = None
                if resp_head is None:
                    # A dead remote copy behind an open ssh tunnel accepts TCP then closes before sending headers.
                    self.policy.healthy[i] = False
                    self.log(f"data parallel: backend {i} ({host}:{port}) closed before responding; routing around it")
                    continue
                self.policy.remember(leave, i)
                status, *rest = resp_head.decode("latin-1").split("\r\n")
                kept = [line for line in rest if line and line.split(":", 1)[0].strip().lower() not in ("connection", "keep-alive")]
                writer.write(("\r\n".join([status, *kept, "Connection: close"]) + "\r\n\r\n").encode("latin-1"))
                while chunk := await up_reader.read(1 << 16):
                    writer.write(chunk)
                    await writer.drain()
                return
            finally:
                self.policy.inflight[i] -= 1
                up_writer.close()
        writer.write(_response("503 Service Unavailable", b'{"error": "no data-parallel backend answers"}'))

    async def serve(self, host: str, port: int, ready=None) -> None:
        server = await asyncio.start_server(self.handle, host, port, limit=1 << 26)
        self.port = server.sockets[0].getsockname()[1]  # the bound port (`port` 0: any free one)
        if ready is not None:
            ready.set()
        async with server:
            await server.serve_forever()
