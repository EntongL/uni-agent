import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(h_ptr, out_ptr,
                N: tl.constexpr,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Triton implementation of nn.GLU(dim=1) on a 2D tensor.

    h has shape (B, 2*N) with x = h[:, :N] and g = h[:, N:2*N].
    out has shape (B, N) and out = x * sigmoid(g).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = h_ptr + offs_m[:, None] * (2 * N) + offs_n[None, :]
    g_ptrs = h_ptr + offs_m[:, None] * (2 * N) + (N + offs_n)[None, :]

    x = tl.load(x_ptrs)
    g = tl.load(g_ptrs)

    res = x * tl.sigmoid(g)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res)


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
        # Reference semantics: y = nn.GLU(dim=1)(x). x is 2D (B, F), F even.
        B, F = x.shape
        N = F // 2
        out = torch.empty((B, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        grid = (triton.cdiv(B, BM), triton.cdiv(N, BN))
        _glu_kernel[grid](x, out, N, BLOCK_M=BM, BLOCK_N=BN)
        return out
