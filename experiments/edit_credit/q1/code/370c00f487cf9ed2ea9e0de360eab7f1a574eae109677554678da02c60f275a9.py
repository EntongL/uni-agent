import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tr_kernel(X, OUT, N, K, p, BLOCK_K: tl.constexpr):
    # X: (B, N, K) contiguous. OUT: (N, B, K).
    # Reference: x = X.transpose(0, 1) -> (N, B, K); y = normalize(x, p, dim=0)
    # so out[n, b, k] = x[b, n, k] / (sum_b |x[b, n, k]|^p)^(1/p).
    # One program handles one (n, k): vector over batch axis b.
    b = tl.arange(0, BLOCK_K)
    nk = tl.program_id(0)
    n = nk // K
    k = nk % K
    xb = tl.load(X + (b * N + n) * K + k)  # shape (B,)
    ax = tl.abs(xb)
    pow_p = tl.exp(p * tl.log(ax))  # |x|^p, exact 0 at x==0
    xp = tl.exp(tl.log(ax) * (1.0 - p))  # x^(1-p) = 1 at x==0
    s = tl.sum(pow_p, 0)  # scalar Lp^p
    inv = tl.exp(-tl.log(s) / p)  # scalar 1 / (Lp^p)^(1/p)
    y = xb * inv  # = x / Lp
    tl.store(OUT + (n * tl.num_programs(1) + b) * K + k, y)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, N, K = x.shape
        out = torch.empty((N, B, K), dtype=x.dtype, device=x.device)
        BLOCK_B = triton.next_power_of_2(B)
        _tr_kernel[(N * K,)](x, out, N, K, self.p, BLOCK_K=BLOCK_B)
        return out
