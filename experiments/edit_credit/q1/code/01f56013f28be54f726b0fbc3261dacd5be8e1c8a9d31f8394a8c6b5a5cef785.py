import torch
import triton
import triton.language as tl


@triton.jit
def _tcs_kernel(X, Out,
                K: tl.constexpr, N: tl.constexpr,
                BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    # X: (K, N) original rows (K=64, N=128). Out: (N, K).
    #   out[r, c] = sum_{j<=c} x[r, j]      r in [0,N), c in [0,K)
    # = cumsum over the N(128) axis, read from row r, written to column c.
    # tile[r, j] = x[r, j] ; cumsum along axis1(j) ; store[r, j]=Out[j, r].
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_j = pid_c * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_r = offs_r < K
    mask_j = offs_j < N
    mask2d = mask_r[:, None] & mask_j[None, :]

    xp = X + offs_r[:, None] * N + offs_j[None, :]   # x[r, j]
    tile = tl.load(xp, mask=mask2d, other=0.0)       # (BLOCK_K, BLOCK_N)
    acc = tl.cumsum(tile, axis=1)                    # cumsum over j (N axis)
    # out[r, c] -> Out[c, r]; transpose indices via store.
    op = Out + offs_j[:, None] * K + offs_r[None, :]
    tl.store(op, tl.trans(acc), mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        if x.dim() == 2 and self.dim1 == 0 and self.dim2 == 1:
            K, N = x.shape  # K=64, N=128
            out = torch.empty((N, K), device=x.device, dtype=x.dtype)
            BK = min(64, triton.next_power_of_2(K))
            BN = min(64, triton.next_power_of_2(N))
            grid = (triton.cdiv(K, BK), triton.cdiv(N, BN))
            _tcs_kernel[grid](x, out, K, N, BK, BN)
            return out
        xt = torch.transpose(x, self.dim1, self.dim2)
        return torch.cumsum(xt, dim=self.dim2)
