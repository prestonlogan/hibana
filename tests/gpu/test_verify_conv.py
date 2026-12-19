"""Bitwise verification convolution, state ownership and capacity-stride tests."""

import pytest
import torch



@pytest.mark.parametrize('batch,steps', [(1, 2), (1, 4), (1, 8), (1, 16), (3, 4), (4, 16)])
@pytest.mark.parametrize('amplitude', [.001, 1., 100.])
@pytest.mark.parametrize('activation', [False, True])
def test_convolution_and_candidate_windows_are_bitwise_identical(batch, steps, amplitude, activation):
    from hibana.kernels.verify_conv import verify_convolve
    from hibana.kernels.conv1d import causal_conv1d_update
    torch.manual_seed(314)
    dim = 10240
    x = (torch.randn(batch * steps, dim, device='cuda') * amplitude).bfloat16()
    state = torch.randn(8, dim, 3, device='cuda', dtype=torch.bfloat16)
    state_before = state.clone()
    slots = torch.tensor([5, 2, 6, 1][:batch], dtype=torch.int32, device='cuda')
    weight = torch.randn(dim, 8, device='cuda', dtype=torch.bfloat16)[:, ::2]
    windows = torch.full((4, 16, dim, 3), -17., device='cuda', dtype=torch.bfloat16)
    expected_windows = windows.clone()
    history = state[slots].transpose(1, 2)
    xs = torch.cat((history, x.view(batch, steps, dim)), 1)
    reference_windows = windows.clone()
    expected = causal_conv1d_update(
        x.view(batch,steps,dim).transpose(1,2), state.clone(), weight,
        activation='silu' if activation else None, conv_state_indices=slots,
        intermediate_conv_window=reference_windows,
        intermediate_state_indices=torch.arange(batch,device=x.device,dtype=torch.int32),
    ).transpose(1,2)
    expected_windows[:batch, :steps] = torch.stack(
        [xs[:, s+1:s+4].transpose(1, 2) for s in range(steps)], 1)
    assert torch.equal(reference_windows, expected_windows)
    actual = verify_convolve(x, state, weight, slots, windows, steps, activation=activation)
    assert torch.equal(actual.view(torch.int16), expected.reshape_as(actual).view(torch.int16))
    assert torch.equal(windows, expected_windows)
    assert torch.equal(state, state_before)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = verify_convolve(x, state, weight, slots, windows, steps, activation=activation)
    windows.fill_(-17.)
    graph.replay()
    assert torch.equal(actual.view(torch.int16), expected.reshape_as(actual).view(torch.int16))
    assert torch.equal(windows, expected_windows)
    assert torch.equal(state, state_before)


@pytest.mark.parametrize('lengths', [(1, 4, 2), (16, 1, 7, 3), (5,)])
def test_ragged_sequences_match_each_sequence_alone(lengths):
    """Packed sequences of their own lengths give each sequence's uniform result, bitwise."""
    from hibana.kernels.verify_conv import verify_convolve
    torch.manual_seed(7)
    dim, steps = 10240, 16
    state = torch.randn(8, dim, 3, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(dim, 8, device='cuda', dtype=torch.bfloat16)[:, ::2]
    slots = torch.tensor([5, 2, 6, 1][:len(lengths)], dtype=torch.int32, device='cuda')
    x = torch.randn(sum(lengths), dim, device='cuda').bfloat16()
    seq = torch.cat([torch.full((n,), i, dtype=torch.int32) for i, n in enumerate(lengths)]).cuda()
    pos = torch.cat([torch.arange(n, dtype=torch.int32) for n in lengths]).cuda()
    windows = torch.full((4, steps, dim, 3), -17., device='cuda', dtype=torch.bfloat16)
    got = verify_convolve(x, state, weight, slots, windows, steps, rows_seq=seq, rows_pos=pos)
    start = 0
    for i, n in enumerate(lengths):
        alone = torch.full((1, steps, dim, 3), -17., device='cuda', dtype=torch.bfloat16)
        want = verify_convolve(x[start:start + n].contiguous(), state, weight, slots[i:i + 1].contiguous(), alone, n)
        assert torch.equal(got[start:start + n].view(torch.int16), want.view(torch.int16))
        assert torch.equal(windows[i, :n], alone[0, :n]) and bool((windows[i, n:] == -17.).all())
        start += n


@pytest.mark.parametrize('ragged', [False, True])
def test_strided_input_matches_contiguous_bitwise(ragged):
    """Row-strided view (a split from a fused qkvz projection) matches its contiguous copy bit for bit."""
    from hibana.kernels.verify_conv import verify_convolve
    torch.manual_seed(19)
    dim, extra, batch, steps = 2560, 1536, 4, 8
    fused = torch.randn(batch * steps, dim + extra, device='cuda', dtype=torch.bfloat16)
    x_strided = fused[:, :dim]
    x_contig = x_strided.contiguous()
    state = torch.randn(8, dim, 3, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(dim, 4, device='cuda', dtype=torch.bfloat16)
    slots = torch.tensor([5, 2, 6, 1], dtype=torch.int32, device='cuda')
    w_ref = torch.full((4, steps, dim, 3), -17., device='cuda', dtype=torch.bfloat16)
    w_got = w_ref.clone()
    kw = {}
    if ragged:
        kw = {"rows_seq": torch.arange(batch, dtype=torch.int32, device='cuda').repeat_interleave(steps),
              "rows_pos": torch.arange(steps, dtype=torch.int32, device='cuda').repeat(batch)}
    ref = verify_convolve(x_contig, state, weight, slots, w_ref, steps, **kw)
    got = verify_convolve(x_strided, state, weight, slots, w_got, steps, **kw)
    assert got.is_contiguous()
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(w_got, w_ref)
