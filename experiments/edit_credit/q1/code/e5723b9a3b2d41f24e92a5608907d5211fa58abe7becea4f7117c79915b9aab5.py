import torch
import triton
import triton.language as tl


@triton.jit
def _tcs_kernel(X, Out,
                B, M, N,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Rank-3 batched operator: out[b, r, c] = sum_{k<=c} x[b, k, r]
    # X: (B, M, N) original rows; Out: (B, N, M).
    pid_b = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_c = tl.program_id(2)

    offs_k = tl.arange(0, M)
    offs_c = pid_c * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_c = offs_c < N

    xp = X + pid_b * M * N + offs_k[:, None] * N + pid_r
    tile = tl.load(xp, mask=mask_c[None, :], other=0.0)  # (M, BLOCK_N)
    acc = tl.cumsum(tile, axis=0)                       # cumsum along M (k)
    row = tl.sum(acc, axis=0)                           # -> (BLOCK_N,)

    op = Out + (pid_b * N + pid_r) * M + offs_c
    tl.store(op, row, mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        if x.dim() == 2 and self.dim1 == 0 and self.dim2 == 1:
            M, N = x.shape
            B = 1
            xb = x.unsqueeze(0)
            out = torch.empty((B, N, M), device=x.device, dtype=x.dtype)
            BLOCK_N = min(64, triton.next_power_of_2(N))
            grid = (B, N, triton.cdiv(N, BLOCK_N))
            _tcs_kernel[grid](xb, out, B, M, N,
                              BLOCK_M=1, BLOCK_N=BLOCK_N)
            return out.reshape(N, M)
        xt = torch.transpose(x, self.dim1, self.dim2)
        return torch.cumsum(xt, dim=self.dim2)
