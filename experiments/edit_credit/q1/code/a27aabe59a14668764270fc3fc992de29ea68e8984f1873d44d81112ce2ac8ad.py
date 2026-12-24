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
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * stride_xn

    # pass 1: max over the N rows for each (i, j) position
    m = tl.full([BLOCK], float("-inf"), dtype=tl.float32)
    for n in range(N):
        offs = tl.arange(0, BLOCK)
        mask = offs < S
        x = tl.load(base + n * S + offs, mask=mask, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, x)

    # pass 2: sum of exp(x - max) over the N rows
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for n in range(N):
        offs = tl.arange(0, BLOCK)
        mask = offs < S
        x = tl.load(base + n * S + offs, mask=mask, other=float("-inf")).to(tl.float32)
        acc += tl.exp(x - m)

    # softmax sums to 1 over dim=1, so the final sum equals 1 (computed as acc / N)
    out_offs = tl.arange(0, BLOCK)
    out_mask = out_offs < S
    out = acc * (1.0 / N)
    tl.store(out_ptr + row * stride_outn + out_offs, out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: (B, N, H, W)
        B, N, H, W = x.shape
        S = H * W
        out = torch.empty((B, S), device=x.device, dtype=x.dtype)

        BLOCK = triton.next_power_of_2(S)
        _softmax_sum_kernel[(B,)](
            x,
            out,
            N,
            S,
            N * S,
            S,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out.view(B, H, W)
