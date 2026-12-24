import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_row_any_kernel(X, Bias, Out,
                         N,
                         BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x_ptrs = X + row * N
    b_ptrs = Bias
    o_ptrs = Out + row

    anyval = 0
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(x_ptrs + offs, mask=mask, other=0.0)
        nz = (x != 0).to(tl.int32)
        anyval = tl.max(tl.where(mask, nz, 0))

    b = tl.load(b_ptrs)
    val = anyval.to(tl.float32) + b
    inner = 0.7978845608028654 * (val + 0.044715 * (val * val * val))
    sig = 1.0 / (1.0 + tl.exp(-inner))
    gelu = val * sig
    tl.store(o_ptrs, gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, 1), dtype=torch.float32, device=x.device)
        BLOCK_N = 1024
        if N > BLOCK_N:
            BLOCK_N = triton.next_power_of_2(N)
        _gelu_row_any_kernel[(B,)](x, self.bias, out, N, BLOCK_N=BLOCK_N)
        return out
