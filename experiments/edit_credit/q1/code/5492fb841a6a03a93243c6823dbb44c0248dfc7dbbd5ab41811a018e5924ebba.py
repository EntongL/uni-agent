import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, OUT, M, N, norm_p, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    # triu(diagonal=0): keep elements where n >= m, zero otherwise
    mask_triu = (offs_n >= pid_m) & mask_n
    x = tl.load(X + pid_m * N + offs_n, mask=mask_triu, other=0.0)
    if norm_p == 2:
        # fro / L2 norm over the last dim of the upper-triangular matrix
        acc = tl.sum(x * x, axis=0)
        val = tl.sqrt(acc)
    else:
        # scalar-norm fallback: sum |x| via x*sign(x) (no tl.abs, NPU-safe)
        sign = tl.where(x >= 0.0, 1.0, -1.0)
        acc = tl.sum(x * sign, axis=0)
        val = acc
    tl.store(OUT + pid_m, val, mask=(pid_m < M))


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        flat = x.reshape(-1, N)
        out = torch.empty((flat.shape[0],), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(1, N))
        _triu_norm_kernel[(flat.shape[0],)](flat, out, x.shape[-2], N, self.norm_p, BLOCK_N)
        return out.reshape(x.shape[:-1])
