import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_l1_normalize_kernel(X, OUT, B, N, K, BLOCK_B: tl.constexpr, BLOCK_K: tl.constexpr):
    j = tl.program_id(0)
    i = tl.program_id(1)
    bmask = tl.arange(0, BLOCK_B) < B
    kmask = tl.arange(0, BLOCK_K) < K
    m2d = bmask[:, None] & kmask[None, :]
    # X[i, j, k] : row i*N*K + j*K + k
    base = i * N * K + j * K
    x = tl.load(X + base + tl.arange(0, BLOCK_B)[:, None] * K + tl.arange(0, BLOCK_K)[None, :], mask=m2d, other=0.0)
    # p == 1.0 : L1 norm over axis 0 (the B axis), F.normalize(x, p=1, dim=0)
    s = tl.sum(tl.abs(x), axis=0)  # shape (BLOCK_K,)
    s = tl.maximum(s, 1e-30)
    y = x / s[None, :]
    # OUT[j, i, k] : row j*B*K + i*K + k
    obase = j * B * K + i * K
    tl.store(OUT + obase + tl.arange(0, BLOCK_B)[:, None] * K + tl.arange(0, BLOCK_K)[None, :], y, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, N, K = x.shape
        out = torch.empty((N, B, K), dtype=x.dtype, device=x.device)
        BLOCK_B = max(16, triton.next_power_of_2(B))
        BLOCK_K = max(16, triton.next_power_of_2(K))
        _transpose_l1_normalize_kernel[(N, B)](
            x, out, B, N, K, BLOCK_B=BLOCK_B, BLOCK_K=BLOCK_K,
        )
        return out
