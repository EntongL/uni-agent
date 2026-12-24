import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_f32_kernel(
    x_ptr,          # pointer to input [B, NF, M, N] fp32
    s_ptr,          # pointer to scalar (fp32)
    out_ptr,        # pointer to output [B, 1, M, N] fp32
    B, NF, M, N,
    BLOCK_SIZE: tl.constexpr,
):
    # one program per output row: idx = b*M + i, covers N contiguous columns
    row = tl.program_id(0)
    i = row % M
    b = row // M

    n0 = tl.arange(0, BLOCK_SIZE)
    base = (b * NF * M + i) * N
    s = 0.0
    for nf in tl.static_range(NF):
        p = x_ptr + base + nf * M * N + n0
        v = tl.load(p, mask=n0 < N, other=0.0)
        s += tl.sum(v)
    mean = s / (NF * N)
    sc = tl.load(s_ptr)
    res = mean * sc
    op = out_ptr + row * N + n0
    tl.store(op, res, mask=n0 < N)


@triton.jit
def _mean_hf_kernel(
    x_ptr,          # pointer to input [B, NF, M, N] bf16/fp16
    s_ptr,          # pointer to scalar (fp32)
    out_ptr,        # pointer to output [B, 1, M, N] same dtype as input
    B, NF, M, N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    i = row % M
    b = row // M

    n0 = tl.arange(0, BLOCK_SIZE)
    base = (b * NF * M + i) * N
    s = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for nf in tl.static_range(NF):
        p = x_ptr + base + nf * M * N + n0
        v = tl.load(p, mask=n0 < N, other=0.0).to(tl.float32)
        s += v
    mean = tl.sum(s) / (NF * N)
    sc = tl.load(s_ptr)
    res = (mean * sc).to(out_ptr.dtype.element_ty)
    op = out_ptr + row * N + n0
    tl.store(op, res, mask=n0 < N)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.scalar_tensor = torch.scalar_tensor(1.0)
        self.num_features = num_features

    def forward(self, x):
        x = x.contiguous()
        B, NF, M, N = x.shape
        out = torch.empty((B, 1, M, N), device=x.device, dtype=x.dtype)
        sc = self.scalar_tensor
        if sc.device != x.device:
            sc = sc.to(x.device)
        if sc.dtype != torch.float32:
            sc = sc.to(torch.float32)
        if not sc.is_contiguous():
            sc = sc.contiguous()

        rows = B * M
        BLOCK_SIZE = _next_pow2(N)
        if x.dtype in (torch.bfloat16, torch.float16):
            kern = _mean_hf_kernel
        else:
            kern = _mean_f32_kernel
        kern[(rows,)](x, sc, out, B, NF, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
