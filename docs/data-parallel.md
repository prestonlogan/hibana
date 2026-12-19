# Data parallel: one copy of a model on each Spark

```bash
uv run hibana serve flashnext --dp 4   # a copy here and on three peers (HIBANA_TP_PEERS), one endpoint on the target's port
uv run hibana serve qwen4 --dp 2       # two copies: this Spark and HIBANA_TP_PEER (or the first of HIBANA_TP_PEERS)
```

`--dp N` serves N copies of one target, each the one-Spark server of the chosen profile, behind one endpoint
(`hibana/launch/dp.py`). Every model serves this way, also those tensor parallel does not cover. A copy decodes at one
Spark's speed; N copies serve about N times the requests. For one request at a time, tensor parallel
([tensor parallel](tensor-parallel.md)) is the faster choice where it applies.

## Setup

The peers are the first N - 1 of `HIBANA_TP_PEERS` (`HIBANA_TP_PEER` for two; ssh targets, `user@host` allowed), any
Sparks this one reaches over ssh: no RDMA link is needed. Before the copies start, each peer gets this checkout, its
Python environment and the model, draft and 3-bit checkpoint, as for tensor parallel. Each peer's copy reads this
Spark's settings (its config file and `HIBANA_*` environment), its paths inside `$HOME` mapped onto the peer's home.

Every copy listens on 127.0.0.1 at the target's port + 100 (Flash-Next: 30104); the peers' copies are reached through
ssh tunnels (local ports + 101, + 102, ...), so none is exposed on the network. The endpoint opens on the target's own
port once every copy answers `/health`.

## Routing

`hibana/launch/router.py` sends each request whole to one copy and pipes its response back unchanged (streams
included). A conversation stays where its prompt is cached: a chat or Messages request is keyed by each prefix of its
messages (with its tools and system prompt), so a later turn goes to the copy that served the earlier one; a completion
by its prompt at every 2,048 characters. A conversation's first message alone does not key it, so unrelated
conversations under one system prompt spread out. A request without a match, or whose copy has more than two requests
in flight beyond the least loaded copy, goes to the least loaded copy. A copy that stops answering is routed around.

`/health` answers 200 when every copy does (`{"backends": [...]}`); `/get_server_info` is the first copy's, with every
copy's under `data_parallel`; `POST /flush_cache` fans out to every copy.

## Measured

Flash-Next `fast` on four Sparks: the 11-item feature check (thinking, sampling, streaming, tools, JSON schema,
`/v1/messages`) passes through the router; 16 concurrent 512-token requests 743 tok/s against 240 on one Spark, 32 at
911 (one Spark's queue rejects that many); four 16K-token conversations at once land on four copies, and their second
turns start in 0.10-0.25 s from the cached prefix (6-7.5 s cold). Bolt `fast` (no tensor-parallel mode): the same
feature check passes; 16 concurrent requests 760 tok/s, 32 at 620-805.

## Limits

- Not with `--tp` (a copy is one Spark) or `--detach` yet.
- SIGTERM or Ctrl-C stops the endpoint and sends each copy SIGTERM (each drains and stores its SSD tier); a copy that
  exits leaves the others serving.
