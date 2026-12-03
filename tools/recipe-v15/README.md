# Recipe v1.5 patch stack

The five patches apply after 0028 on the recipe's Hibana pin `d474b74d5a892b2cd1cc8fc50cb17946e2a539bb`. The verified recipe checkout is `f87b8dc938de2b756e37cffe4085dc281fb060b7`. The files are in apply order and include the CPU regressions.

1. Copy `patches/0029-*.patch` through `patches/0033-*.patch` into the recipe's `patches/` directory.
2. Insert [Dockerfile.snippet](Dockerfile.snippet) after the recipe's 0028 block and before the final image checks. Keep the existing `COPY patches/ /opt/patches/` and Hibana pin.
3. Use [CHANGELOG-draft.md](CHANGELOG-draft.md) for release notes. Build the recipe image and validate the guard, budgets and MoE controls on the Spark before shipping.

The two guard patches share the same exact token-span match in the combined tree. The visible guard's opt-in finish reason stays off by default. The long low-novelty reasoning floor and explicit budgets have the behavior described in the changelog.

For the discrete RTX PRO 6000 port, also copy 0034 and place [Dockerfile.sm120.snippet](Dockerfile.sm120.snippet) after the fixes snippet. Build for the target architecture, set `HIBANA_CUDA_ARCH=12.0a` for SM120, and use the GB10 defaults on the Spark.
