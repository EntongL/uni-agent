import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(
    x_ptr,
    out_ptr,
    N,            # number of rows along dim=1
    S,            # number of trailing elements
    stride_xn,    # stride between consecutive rows (N*S)
    stride_outn,  # stride between consecutive outputs (S)
    BN: tl.constexpr,   # rows per tile
    BS: tl.constexpr,   # elements per row per tile
):
    row = tl.program_id(0)
    base = x_ptr + row * stride_xn

    s_offs = tl.arange(0, BS)
    n_offs = tl.arange(0, BN)
    s_mask = s_offs < S

    # pass 1: per-column max over the N rows
    m = tl.full([BN, BS], float("-inf"), dtype=tl.float32)
    for n0 in range(0, N, BN):
        n = n0 + n_offs
        n_mask = n < N
        x = tl.load(
            base + n[:, None] * S + s_offs[None, :],
            mask=n_mask[:, None] & s_mask[None, :],
            other=float("-inf"),
        ).to(tl.float32)
        m = tl.maximum(m, x)

    # pass 2: per-column sum of exp(x - max)
    acc = tl.zeros([BN, BS], dtype=tl.float32)
    for n0 in range(0, N, BN):
        n = n0 + n_offs
        n_mask = n < N
        x = tl.load(
            base + n[:, None] * S + s_offs[None, :],
            mask=n_mask[:, None] & s_mask[None, :],
            other=float("-inf"),
        ).to(tl.float32)
        acc += tl.exp(x - m)

    # reduce over the N (dim=1) rows -> per (i, j) sum, then normalize
    m_sum = tl.sum(m, axis=0)
    d_sum = tl.sum(acc, axis=0)
    out = d_sum * tl.exp(-m_sum)
    tl.store(out_ptr + row * stride_outn + s_offs, out, mask=s_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: (B, N, H, W)
        B, N, H, W = x.shape
        S = H * W
        out = torch.empty((B, S), device=x.device, dtype=x.dtype)

        BS = 128
        BN = 8
        _softmax_sum_kernel[(B,)](
            x,
            out,
            N,
            S,
            N * S,
            S,
            BN=BN,
            BS=BS,
            num_warps=4,
        )
        return out.view(B, H, W)
