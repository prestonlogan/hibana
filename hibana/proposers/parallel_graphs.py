"""Draft graphs per (batch bucket, depth) for parallel draft backbones and vocabulary projection: a round at depth d
drafts a block of d + 1 rows, at the pairs the verify graphs use.

HIBANA_DRAFT_SPLIT=k (0 < k < layers) captures each pair as two graphs, the embedding and the first k layers, then the
rest: the GPU starts on the short first graph while the host still launches the long second one (a graph launch costs
the host ~0.6 us per kernel and the first kernel waits for it). Same kernels in the same order, so the drafts are
identical."""
import os

import torch

from hibana.engine import graph_set


class ParallelGraphs:
    def __init__(self, proposer, depths):
        self.proposer = proposer
        # sorted, so tensor-parallel ranks capture in one order (the 27B's head gathers inside the draft graph)
        self.sizes = {depth: tuple(buckets) for depth, buckets in sorted(depths.items())}
        self.pool = torch.cuda.graph_pool_handle()
        self.static, self.graphs = {}, {}

    def capture(self, log=None):
        import flashinfer
        from hibana.kernels.draft_selection import greedy_lattice, sampled_lattice
        p, device = self.proposer, self.proposer.context.device
        for depth, buckets in self.sizes.items():
            s = depth + 1
            for batch in buckets:
                st = dict(tokens=torch.zeros((batch, s), dtype=torch.int64, device=device),
                          positions=torch.zeros(batch * s, dtype=torch.int64, device=device),
                          pages=torch.arange(batch * s, dtype=torch.int64, device=device),
                          qo=torch.arange(0, (batch + 1) * s, s, dtype=torch.int32, device=device),
                          kv=torch.zeros(batch + 1, dtype=torch.int32, device=device),
                          indices=torch.zeros(batch * (p.window + s), dtype=torch.int32, device=device),
                          last=torch.ones(batch, dtype=torch.int32, device=device),
                          lat_params=torch.tensor([[1.0, 0.0, 1.0, 1.0, 1.0, 0.0]] * batch, dtype=torch.float32, device=device),
                          lat_rng=torch.zeros((batch, 2), dtype=torch.int64, device=device),
                          host_lat_params=torch.empty((batch, 6), dtype=torch.float32, pin_memory=True),
                          host_lat_rng=torch.empty((batch, 2), dtype=torch.int64, pin_memory=True))
                # each pair its own wrapper: a graph keeps the plan (and kernel) it was captured with
                st['wrapper'] = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                    p.workspace, 'NHD', use_cuda_graph=True, qo_indptr_buf=st['qo'],
                    paged_kv_indptr_buf=st['kv'], paged_kv_indices_buf=st['indices'],
                    paged_kv_last_page_len_buf=st['last'])
                self.static[batch, depth] = st
                if getattr(p.model, 'uses_context_anchor', False):
                    st['anchor_features'] = torch.zeros((batch, p.model.hidden), dtype=torch.bfloat16, device=device)
                p._plan(st['wrapper'], [torch.arange(i * s, (i + 1) * s, device=device) for i in range(batch)], batch, s)
                split = int(os.environ.get('HIBANA_DRAFT_SPLIT', '0') or 0)
                if not 0 < split < getattr(p.model, 'layers', 0):
                    split = 0

                def tail(st=st, hidden=None):
                    st['hidden'] = p.model.forward(st['tokens'], st['positions'], st['pages'], p.caches, st['wrapper'],
                                                   **({} if hidden is None else dict(start=split, hidden=hidden)))[:, 1:]
                    st['candidates'], st['scores'] = p.select(st['hidden'], st['tokens'][:, 0], st.get('anchor_features'))
                    st['sampled_tokens'], st['sampled_laws'] = sampled_lattice(
                        st['candidates'], st['scores'], st['lat_params'], st['lat_rng'])
                if split:
                    def head(st=st):
                        st['mid'] = p.model.forward(st['tokens'], st['positions'], st['pages'], p.caches, st['wrapper'], stop=split)
                    first = graph_set.capture(self.pool, head)
                    first.replay()  # real values in st['mid'] for the second graph's warm-up
                    torch.cuda.synchronize()
                    second = graph_set.capture(self.pool, lambda st=st: tail(st, st['mid']))
                    self.graphs[batch, depth] = (first, second)
                else:
                    self.graphs[batch, depth] = (graph_set.capture(self.pool, tail),)
                if log:
                    log(f'  captured {p.name} backbone/projection graph for batch {batch}, depth {depth}')
            greedy_lattice(st['candidates'], st['scores'])  # its steps are a compile-time constant: compiled here, not mid-serving

    def run(self, tokens, positions, pages, histories, *, anchor_features=None, lat_params=None, lat_rng=None):
        p, (batch, s) = self.proposer, tokens.shape
        depth = s - 1
        if depth not in self.sizes:
            raise ValueError(f'uncaptured draft depth {depth}')
        size = graph_set.pick(self.sizes[depth], batch)  # the verify graphs' bucket for this batch
        st = self.static[size, depth]
        st['tokens'][:batch].copy_(tokens)
        st['positions'][:batch * s].copy_(positions)
        st['pages'][:batch * s].copy_(pages)
        if 'anchor_features' in st:
            st['anchor_features'].zero_()
            st['anchor_features'][:batch].copy_(anchor_features)
        if lat_params is not None:
            hp = st['host_lat_params']
            hr = st['host_lat_rng']
            for i, row in enumerate(lat_params):
                hp[i, 0], hp[i, 1], hp[i, 2], hp[i, 3] = row[0], row[1], row[2], row[3]
                hp[i, 4], hp[i, 5] = (row[4], row[5]) if len(row) > 5 else (1.0, 0.0)
            for i, row in enumerate(lat_rng):
                hr[i, 0], hr[i, 1] = row[0], row[1]
            if size > batch:
                hp[batch:, 0] = 1.0
                hp[batch:, 1] = 0.0
                hp[batch:, 2] = 1.0
                hp[batch:, 3] = 1.0
                hp[batch:, 4] = 1.0
                hp[batch:, 5] = 0.0
                hr[batch:].zero_()
            st['lat_params'].copy_(hp, non_blocking=True)
            st['lat_rng'].copy_(hr, non_blocking=True)
        padded = list(histories)
        if size > batch:
            st['tokens'][batch:].zero_()
            st['positions'][batch * s:].zero_()
            dummy = torch.arange((size - batch) * s, device=tokens.device)
            st['pages'][batch * s:].copy_(dummy)
            padded += [dummy[i * s:(i + 1) * s] for i in range(size - batch)]
        p._plan(st['wrapper'], padded, size, s)
        for graph in self.graphs[size, depth]:
            graph.replay()
        if lat_params is not None:
            return st['hidden'][:batch], st['candidates'][:batch], st['scores'][:batch], st['sampled_tokens'][:batch], st['sampled_laws'][:batch]
        # Borrowed only until next replay; proposal sampling creates owned IDs/q.
        return st['hidden'][:batch], st['candidates'][:batch], st['scores'][:batch]
