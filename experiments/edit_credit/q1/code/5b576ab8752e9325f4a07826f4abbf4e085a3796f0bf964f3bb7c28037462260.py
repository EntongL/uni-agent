import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maximum_zeros_softplus_kernel(
    lin_ptr,    # [M, N] linear1 output (contiguous), input to max(.,0) then softplus
    out_ptr,    # [M, N] result
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(lin_ptr + offs, mask=mask)
    # torch.maximum(x, zeros_like(x)) == relu == x.clamp_min(0)
    x = tl.maximum(x, 0.0)
    # softplus with beta=1, threshold=20: log1p(exp(x)); x >= 0 here
    sp = tl.where(x < 20.0, tl.log(1.0 + tl.exp(x)), x)

    tl.store(out_ptr + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()
        self.in_features = in_features
        self.out_features = 512

    def forward(self, x):
        # Heavy GEMM (y = x @ W^T + b) in one fused, optimized kernel.
        lin = F.linear(x, self.linear1.weight, self.linear1.bias)
        lin = lin.contiguous()

        M = lin.shape[0]
        N = lin.shape[1]
        total = M * N
        out = torch.empty_like(lin)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _maximum_zeros_softplus_kernel[grid](lin, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
