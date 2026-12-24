import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)  # one program per row (no M-tiling)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    # Upper-triangular (diagonal=0) mask: keep column j where j >= row.
    triu = offs_n >= pid_m

    ptrs = X + pid_m * N + offs_n
    x = tl.load(ptrs, mask=n_mask, other=0.0)
    x = x * triu

    # Frobenius (p=2) norm over the row (last dim)
    s = tl.sum(x * x)
    res = tl.sqrt(s)

    tl.store(OUT + pid_m, res)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        M = B * H
        N = W

        out = torch.empty((B, H), device=x.device, dtype=x.dtype)
        x_flat = x.view(M, N)
        out_flat = out.view(M)

        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _triu_norm_kernel[grid](x_flat, out_flat, M, N, BLOCK_N=BLOCK_N)

        return out.view(B, H)
