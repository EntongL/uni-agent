import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fmod_kernel(x_ptr, out_ptr, divisor, eps, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    var = tl.sum(x * x) / N
    inv = tl.math.rsqrt(var + eps)
    y = x * inv
    # fmod: y - trunc(y / divisor) * divisor ; int cast truncates toward zero
    q = (y / divisor).to(tl.int32).to(tl.float32)
    y = y - q * divisor
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embed_dim, divisor, eps):
        super().__init__()
        self.embed_dim = embed_dim
        self.divisor = divisor
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.embed_dim
        BLOCK_N = triton.next_power_of_2(N)
        _rmsnorm_fmod_kernel[(x.shape[0],)](
            x, out, self.divisor, self.eps, N, BLOCK_N=BLOCK_N
        )
        return out
