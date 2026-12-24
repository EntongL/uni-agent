import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, OUT,
                n_rows, half,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < n_rows) & (offs_n[None, :] < half)
    a_ptrs = X + offs_m[:, None] * (2 * half) + offs_n[None, :]
    b_ptrs = X + offs_m[:, None] * (2 * half) + offs_n[None, :] + half
    a = tl.load(a_ptrs, mask=mask, other=0.0)
    b = tl.load(b_ptrs, mask=mask, other=0.0)
    out = a * tl.sigmoid(b)
    out_ptrs = OUT + offs_m[:, None] * half + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        n_rows = x.shape[0]
        half = self.in_features // 2
        out = torch.empty((n_rows, half), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(n_rows, BLOCK_M), triton.cdiv(half, BLOCK_N))
        _glu_kernel[grid](x, out, n_rows, half, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
