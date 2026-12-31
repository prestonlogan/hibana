# GLM-5.4 code layout

The GLM-5.4 implementation lives in `hibana/v1/models/glm54/`.

| Path inside this folder | Responsibility |
|---|---|
| `engine.py`, `round.py`, `graphs.py`, `cache_policy.py` | v1 contract, generation, speculative verification, graph capture and prefix state |
| `loop.py` | Request handling on rank 0 and coordination with the other ranks |
| `settings.py`, `profiles.py`, `chat.py` | Launch defaults, the exact profile and chat metadata |
| `draft/` | DFlash2 weights, execution, graph capture and draft kernels |
| `target/` | Model geometry, weight loading, TP4 layers, replay and RDMA transport |
| `target/kernels/` | Attention, MoE, indexer, router and prefill reductions, including CUDA sources in `csrc/` |

The shared code connects the model to Hibana.

| Shared module | How GLM-5.4 uses it |
|---|---|
| `hibana/target.py`, `hibana/cli.py` and `hibana/launch/` | Target registration, process launch, configuration and health checks |
| `hibana/distributed.py` and `hibana/kernels/rdma_oneshot.py` | TP4 RoCE ring bootstrap used by `target/fabric.py` |
| `hibana/v1/contract.py` & `hibana/v1/runtime/acceptance.py` | Shared v1 engine contract and acceptance helpers |
| `hibana/tokenizer.py` and `hibana/api/` | Snapshot tokenizer, templates, tool parsing and HTTP endpoints |
