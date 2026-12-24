import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_split_kernel(X, Out,
                      N, half,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # GLU(dim=1) over x of shape (N, M): out[i, j] = x[i, j] * sigmoid(x[i, j + half]),
    # shape (N, half). All arithmetic stays in float32 (input dtype) so the NPU backend
    # does not emit an unsupported float_to_double cast.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m < N)[:, None] & (offs_n < half)[None, :]
    base = offs_m[:, None] * N + offs_n[None, :]
    a = tl.load(X + base, mask=mask, other=0.0)
    b = tl.load(X + base + half, mask=mask, other=0.0)
    res = a * tl.sigmoid(b)
    tl.store(Out + base, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        N, M = x.shape
        half = M // 2
        out = torch.empty(N, half, device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(half, BLOCK_N))
        _glu_split_kernel[grid](x, out, N, half, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
