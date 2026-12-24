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

    BT: tl.constexpr = BN * BS
    flat = tl.arange(0, BT)
    n_offs = flat // BS
    s_offs = flat % BS
    n_mask = n_offs < N
    s_mask = s_offs < S
    mask = n_mask & s_mask

    # pass 1: max over the N rows for each (i, j)
    m = tl.full([BT], float("-inf"), dtype=tl.float32)
    for n0 in range(0, N, BN):
        idx = base + (n0 + n_offs) * S + s_offs
        x = tl.load(idx, mask=mask, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, x)

    # pass 2: sum of exp(x - max) over the N rows
    acc = tl.zeros([BT], dtype=tl.float32)
    for n0 in range(0, N, BN):
        idx = base + (n0 + n_offs) * S + s_offs
        x = tl.load(idx, mask=mask, other=float("-inf")).to(tl.float32)
        acc += tl.exp(x - m)

    # reduce over the N (dim=1) rows -> per (i, j) sum, then normalize
    m2 = tl.reshape(m, (BN, BS))
    a2 = tl.reshape(acc, (BN, BS))
    m_sum = tl.sum(m2, axis=0)
    d_sum = tl.sum(a2, axis=0)
    out = d_sum * tl.exp(-m_sum)

    s_offs2 = tl.arange(0, BS)
    tl.store(out_ptr + row * stride_outn + s_offs2, out, mask=s_offs2 < S)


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
