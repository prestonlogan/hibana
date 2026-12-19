# Tensor parallel: the 27B, Flash-Next, Qwen4, Nemotron and Bolt on 2 or 4 Sparks

```bash
uv run hibana serve 27b --tp 2         # rank 0 here (http://127.0.0.1:30001), rank 1 on the peer; --exact, --throughput
uv run hibana serve flashnext --tp 2   # Flash-Next the same way (http://127.0.0.1:30004; MTP draft, its calibrated 3-bit trunk)
uv run hibana serve flashnext --tp 4   # four Sparks (HIBANA_TP_PEERS="host1,host2,host3", or user@host per peer)
uv run hibana serve 27b --tp 4         # 27B on four Sparks the same way
uv run hibana serve qwen4 --tp 4       # Qwen4 the same way (its DFlash2 drafter in exact and fast, MTP in throughput)
uv run hibana serve nemotron --tp 4    # Nemotron Super in fast or throughput (its 3-bit experts split by expert)
uv run hibana serve bolt --tp 4        # Bolt in every profile
uv run hibana status                   # chat, launch and verify work as on one Spark; --detach and stop too
uv run hibana dev tp-comm --tp 4       # the RDMA all-reduce/all-gather against NCCL across 2 or 4 Sparks (--tp 2 default)
uv run hibana dev tp-draft-head --tp 4 # the vocabulary-parallel draft head against the whole-vocabulary one
```

`--tp 2` and `--tp 4` are the single-Spark command with the peer Sparks added (`hibana/launch/tp.py`): the same
settings, preflight, downloads and 3-bit checkpoint, then rank 0 here and ranks `1..tp-1` on the peers:
`HIBANA_TP_PEER` for two Sparks (it wins over `HIBANA_TP_PEERS`, so a config naming four Sparks still serves two),
`HIBANA_TP_PEERS` (comma-separated ssh targets), else hosts at the other end of RoCE links that answer ssh. A
4-Spark ring shows rank 0 only its two neighbors, so `--tp 4` on a ring needs `HIBANA_TP_PEERS`. Before each serve it mirrors the checkout to each peer in parallel (`rsync --delete`, `.git`
included: it replaces whatever is at that path there), syncs each peer's Python environment (`uv sync --frozen`; uv is
copied there if missing), and copies the model, draft and 3-bit checkpoint (rsync copies only what changed). Paths
inside `$HOME` map onto each peer's own `$HOME`, so peers may run under different usernames (`user@host`). Every rank
runs `hibana engine ... --tp N --tp-rank R`; when they meet, rank 0 broadcasts the `EngineConfig` it resolved (each
rank remaps home-relative paths onto its own `$HOME`). SIGTERM or Ctrl-C reaches rank 0 alone: it drains its requests,
and the stop it broadcasts ends the other ranks; with the SSD tier on, every rank stores its cached prefixes first
(below). In LXD/Incus containers whose CPU set has holes, each rank restarts itself in a namespace whose CPU lists agree
with `/proc/cpuinfo` (`hibana/launch/lxcfs.py`), which keeps `import torch` from corrupting its heap.

Paths outside `$HOME` must exist at the same location on every Spark. The RDMA transport is a
torch extension each rank builds on first use, against the system's ibverbs headers or a copy the launcher unpacks
into the environment (`HIBANA_TP_ALLREDUCE=nccl` needs neither). A rank killed while it builds a torch extension leaves
`~/.cache/torch_extensions/<python>_<cuda>/<extension>/lock` behind; the next start of that rank waits on it forever
while the other ranks' collectives time out, so remove a stale `lock` (no build running).

**A failed rank.** Every rank above 0 holds a TCP connection to the primary (keepalive about 5 s for a host that
vanishes). When a rank ends, however it ends, the others end within a second instead of waiting in their next
collective for NCCL's 10-minute timeout, and `hibana serve` restarts the pair (up to 5 times in 10 minutes; then it
stops and says so). Measured on the 27B: rank 1 or rank 0 SIGKILLed, serving again 26 s later.

**Cached prefixes.** The SSD tier ([operations](operations.md)) runs on both ranks: each stores its
own heads of every stored prefix under `$HIBANA_RESULTS/ssd/<target>` on its own Spark (`HIBANA_SSD_GIB` is per Spark). Both ranks
decide alike, as their schedulers do: a write counts once it completed on both ranks (failed if it failed on
either), a restore goes ahead only if both read every object intact, and a restart lists only the prefixes both
stored. The tier runs on both ranks or on neither (a store that cannot open turns it off on both).

## Design

SGLang's layout, with mini-sglang's names (`hibana/distributed.py`, `hibana/weights/sharding.py`):

| Projection | Role | Per rank |
|---|---|---|
| attention q\|k\|v | `ColumnParallel((2q, kv, kv))` | 12 of 24 heads, 2 of 4 KV heads |
| attention o_proj, GDN out_proj, MLP down | `ROW_PARALLEL` + all-reduce (RDMA one-shot) | half the input columns |
| GDN in_proj q\|k\|v\|z, b\|a, conv, A_log, dt_bias | `ColumnParallel` by head | 8 of 16 key heads, 24 of 48 value heads |
| MLP gate\|up | `ColumnParallel((I, I))` | 8704 of 17408 |
| lm_head | `ColumnParallel((V,))` + all-gather | half the vocabulary |
| embedding, norms, the DFlash2 draft | replicated | |

The loaders cut each checkpoint tensor by its role (`Shard.rows` / `Shard.cols`): FP8 and NVFP4 weights and block
scales, and the calibrated 3-bit copies' packed fragments (32-row and 128-column units), so every rank serves its part
of the same calibrated weights. `Target.shard` gives the pools, kernels and graphs each rank's geometry.

Every rank runs the whole engine (scheduler, speculation, CUDA graphs). The primary rank owns HTTP; at every point
where it applies commands (`EngineLoop._publish`) it broadcasts them, and the other ranks apply the same ones there, so
all schedulers take identical steps and the logits (all-reduced, then all-gathered) are identical on every rank.
Decisions that read local memory take the minimum over ranks. Request constraints travel as their grammar source and
compile again on each rank; sampled requests get one seed for all ranks. An engine failure ends the process, and
the other ranks follow within a second (see "A failed rank" above).

## Outputs

TP=2 is not bitwise TP=1: summing two partial products in another order moves the logits as much as any other
reassociation (outputs can flip at near ties), and TP=1 is unchanged by the tensor-parallel code. Flash-Next's
verification scales less than its bytes: the hyper-connection mixers, router and elementwise kernels are replicated.

## Profiling

```bash
HIBANA_TP_PREFIX="nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --delay=420 --duration=20 -o /path/tp2_%h" uv run hibana serve 27b --tp 2   # then keep requests flowing
```

Both ranks run under the prefix; `%h` names each host's report, and nsys ends the session after the window.

## The link

Each Spark's ConnectX-7 port reaches the GB10 through two PCIe Gen5 x4 halves, the two RDMA devices NCCL uses
together (about 22 GB/s for a large all-reduce). DGX Spark has no GPUDirect RDMA, so NCCL stages through host
buffers and every collective pays a fixed 20-45 us however small it is; a decode or verification all-reduce moves
only 160 KiB, so that fixed cost is its whole time.

Two ranks need one exchange, not a ring's two steps. `kernels/rdma_oneshot.py` registers cudaHostAlloc buffers
with both RDMA devices; a kernel copies the partial in and rings a doorbell, a busy-polling CPU thread posts the
RDMA writes (half per device, each followed by a flag), and the peer's kernel waits on the flags and adds. Only
one GPU thread polls the flags (with every block polling, the NIC's flag writes contended with them). Inside a
CUDA graph a 160 KiB all-reduce takes 19 us against NCCL's 51. The one-shot takes messages up to 4 MiB
(verification of up to 25 requests, prefill chunks of up to 409 tokens); larger prefill chunks stay on NCCL's
ring, where bandwidth sets the time.

Four ranks (`--tp 4`) auto-discover the physical ConnectX-7 topology at startup with UD beacons (`LinkProbe`):
- **Switched fabric (all-to-all mesh):** 1-hop simultaneous RDMA writes to all three peers across both PCIe halves.
- **Direct-cabled 4-Spark ring (no switch, two 200 Gbps QSFP ports per Spark):** works out of the box over RoCE v1
  (no root or QSFP IPv4 setup required; NCCL's control-plane collectives use the LAN socket interface, and the
  engine loop's per-step command broadcast rides the RDMA transport instead: about 0.05 ms against 1 ms on NCCL's
  sockets). Decode-sized messages
  (< 512 KiB) and `all_gather` take a 2-hop cut-through bidirectional ring (14.0 us at 10 KiB, 19.6 us at 40 KiB,
  41.1 us at 160 KiB inside a CUDA graph, summing in canonical rank order `0..3` so every rank holds identical bits).
  Large prefill all-reduces (>= 512 KiB) switch to a bidirectional ring reduce-scatter plus 3-hop cut-through
  all-gather, halving wire traffic from `3.0x M` to `1.5x M` per Spark (`455 us` / `9.2 GB/s` at 4 MiB, `2.38 ms` at
  20 MiB). Each hop of the reduce-scatter rounds its partial sum to BF16, as NCCL's ring does: every rank still holds
  the same bits, which can differ from the FP32 rank-order sum by those roundings.

The transport costs one busy CPU core per rank. `hibana dev tp-comm [--tp 2|4]` measures RDMA against NCCL.

## Flash-Next

The same roles on Flash-Next's layers (`model/flashnext/`): attention q|k|v by head (12 of 24 and 1 of 2 KV heads at
TP=2; 6 of 24 query heads and 1 replicated KV head at TP=4, where ranks 0-1 share KV head 0 and ranks 2-3 share KV
head 1), GDN by head (8/4 of 16 key heads, 24/12 of 48 value heads), o_proj and out_proj row-parallel, and every
expert's intermediate split, routed and shared alike (320 or 160 of 640 columns: gate|up column-parallel, down
row-parallel), so each rank streams its slice of every selected expert and the decoder layer all-reduces one partial
sum per block. The 3-bit routed experts (the default when the W3 checkpoint carries them) are split by expert instead
(`sharding.ExpertParallel`: 256 experts per rank at TP=2, 128 at TP=4 = 11.5 GiB of experts, 26.9 GiB weights in all),
and `kernels/w3_moe.py` skips pairs routed to other ranks' experts. FlashInfer's fused NVFP4 MoE runs both 320-column
(TP=2) and 160-column (TP=4) experts directly. FP8 trunk parts are quantized with the whole matrix's scale, and the
calibrated 3-bit copies load the same parts; parts whose local `in_features` or `out_features` are not a multiple of
128 stay FP8 (`shared_down` at TP=2 and TP=4, and `shared_gate_up` at TP=4). The hyper-connection mixers, router,
indexer and PLE read the whole (replicated) stream and stay whole on every rank; the lm_head is vocabulary-parallel.

The PLE table (47.7 GiB: 16 heads of 20M rows of 160 bytes) is split by head instead
(`model/flashnext/ple.py:ResidentRows`): each rank keeps `16 / tp` heads in device memory (23.8 GiB at TP=2, 11.9 GiB
at TP=4, read from the checkpoint at load), gathers a forward's rows on the device and all-gathers them, so nothing
waits on the NVMe. `HIBANA_PLE_RESIDENT=0` keeps the host gather.

The MTP draft layer is replicated and drafts through the target's vocabulary-parallel lm_head
(`proposers/draft_head.py:VocabParallelHead`): each rank scores its slice of the vocabulary with its 3-bit copy,
the ranks exchange their best eight, and the rank holding each candidate's FP8 row rescores it, so the pick is the
whole-vocabulary shortlist head's (`hibana dev tp-draft-head --tp 4` checks that the picks are identical; 3.0-3.6x
faster than a single Spark's whole head).

## Qwen4

Qwen4 runs Flash-Next's model code at a smaller size, so the same split applies: 8 or 4 of 16 query heads (its 2 KV
heads 1 per rank at TP=2, replicated across rank pairs at TP=4), GDN by head, and its NVFP4 experts' 512 columns split
(256 or 128 per rank) through FlashInfer's fused MoE, as its own small-call kernel is built for whole experts. Its K/V
stay NVFP4 tensor-parallel, as on one Spark (the model rounds them through FP4 itself). DFlash2's selector reads the
low-bit copy of the vocabulary through `VocabParallelHead.topk`: each rank shortlists from its slice and the FP8 rows
rescore the shortlist, so every rank drafts the same global token ids, as it must for the ranks to verify one block.

Four Sparks against one (`fast`, greedy, 512 tokens; 4-task quick suite, 80 items each, paired): 203 against 133
tok/s for one request, 361 against 196 for four; 91.6% against 89.7% (p 0.26).

## Nemotron

Nemotron Super's blocks split as follows (`model/nemotron/`):

- Mamba-2 by head: 64 or 32 of 128 heads per rank with their B/C groups (4 or 2 of 8), so the recurrence, the
  causal convolution and the gated norm's groups of 1024 stay local; `in_proj` column-parallel over its z, x, B, C and
  dt blocks, `out_proj` row-parallel.
- Attention by head (16 or 8 of 32 query heads; its 2 KV heads one per rank at TP=2, replicated across rank pairs at TP=4).
- The latent MoE: the router and `fc1_latent`/`fc2_latent` whole on every rank; the 3-bit routed experts split by
  expert (256 or 128 of 512 per rank), so each rank's latent sum is partial and `fc2_latent` of it a partial output;
  the shared expert split by column in whole 128-column chunks, as the small-call kernel (`csrc/nemotron_moe.cu`)
  steps through it: 2688 each at TP=2, 1408, 1408, 1280 and 1280 at TP=4 (`sharding.ChunkColumnParallel`). One
  all-reduce per block.
- The MTP head whole on every rank (every expert), drafting through the vocabulary-parallel head.

A rank holds 16.6 GiB of weights at TP=4 (10.7 GiB of experts) and decode reads 2.13 GB a token, against 5.94 on one
Spark. The 3-bit copy of a rank's Mamba `in_proj` (4640 rows at TP=4) is padded to whole 128-row blocks
(`w3.pad_rows`). Four Sparks against one (`fast`, greedy, 512 tokens; 4-task quick suite, 80 items each, paired): 205
against 101 tok/s for one request, 324 against 167 for four; 90.9% against 88.8% (p 0.21).

`exact` serves on one Spark: its NVFP4 experts (the small-call kernel and b12x) are not split.

## Bolt

Bolt shares Nemotron's Mamba and attention blocks and splits them the same way; its packed projections
(`model/bolt/linear.py`) shard by rows and by whole 32- or 256-value blocks along K (Q8_0, IQ2_XXS), NVFP4 as
ModelOpt's. Each Puzzle MoE block keeps its own experts' range on each rank (every block's count, 240 to 496, divides
by four); a routed pair naming another rank's expert goes to this rank's first expert at weight 0, so its IQ2 expert
kernels (b12x, fp8) run unchanged on the local experts. The shared expert splits in whole 256-column IQ2 blocks
(1536, 1280, 1280, 1280 of 5376 at TP=4). The router and latent projections stay whole; one all-reduce per block.
The lm_head is vocabulary-parallel, and the LiLiCorr drafter's low-bit head copy holds a rank's rows, all-gathered.

Four Sparks against one (`fast`, greedy, 512 tokens; 4-task quick suite, 80 items each, paired): 154 against 95
tok/s for one request, 261 against 171 for four; 90.0% against 88.1% (p 0.29). A seeded sampled request does not
always repeat itself, on one Spark as on four (b12x's MoE is nondeterministic).

## Limits

- The 27B with DFlash2, not MTP; Flash-Next with MTP (its DFlash2 serves on one Spark); Qwen4 with either;
  Nemotron in `fast` and `throughput` (its `exact` serves on one Spark); Bolt in every profile; Inkling on one
  Spark. A reduced
  draft vocabulary (`HIBANA_DRAFT_VOCAB`) is not served tensor-parallel.
- A `--draft DIR` checkpoint is copied to the peer at the same path before the pair starts.
- Pool sizes, admission's memory floor and every scheduler step are collectives across the ranks: call the executor
  and scheduler only from the engine loop, which keeps them in lockstep.
- The one-shot pairs each RDMA device with the peer's in name order (on two Sparks, the same-named ones).
