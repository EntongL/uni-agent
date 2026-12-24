import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(
    X, Out,
    stride_xb, stride_xd, stride_xc,
    stride_ob, stride_od, stride_oc,
    N: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    TOTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npid = tl.num_programs(0)

    # Loop over output (b, d, c) elements in tiles.
    for idx in range(pid, TOTAL, npid):
        c = idx % C
        t = (idx // C) % D
        b = idx // (C * D)

        base = X + b * stride_xb + t * stride_xd + c * stride_xc

        offs = tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(base + offs * stride_xd, mask=mask, other=float("-inf"))

        xmax = tl.max(x, axis=0)
        e = tl.exp(x - xmax)
        s = tl.sum(e, axis=0)
        val = s / s

        obase = Out + b * stride_ob + t * stride_od + c * stride_oc
        tl.store(obase, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, N, D, C = x.shape
        out = torch.empty((B, D, C), dtype=x.dtype, device=x.device)

        BLOCK = triton.next_power_of_2(N)
        TOTAL = B * D * C
        grid = (256,)
        _softmax_sum_kernel[grid](
            x, out,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            N=N,
            C=C,
            D=D,
            TOTAL=TOTAL,
            BLOCK=BLOCK,
        )
        return out
