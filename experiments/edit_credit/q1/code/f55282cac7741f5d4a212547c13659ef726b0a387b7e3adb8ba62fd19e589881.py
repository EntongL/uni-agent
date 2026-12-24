import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(X, Out,
                             M, N,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # Load X[k, r] as tile[r, k] -> tile[r, k] = X[k, r]
    xp = X + offs_n[:, None] * M + offs_m[None, :]
    vals = tl.load(xp, mask=mask2d, other=0.0)

    # Cumsum along axis 1 (the k axis)
    acc = tl.cumsum(vals, axis=1)

    # Store Out[r, c]
    op = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(op, acc, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        if x.dim() == 2 and self.dim1 == 0 and self.dim2 == 1:
            M, N = x.shape  # M = original rows, N = original cols
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BLOCK_M = min(64, triton.next_power_of_2(M))
            BLOCK_N = min(64, triton.next_power_of_2(N))
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _transpose_cumsum_kernel[grid](x, out, M, N,
                                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
            return out
        # Generic fallback for other dim combinations.
        xt = torch.transpose(x, self.dim1, self.dim2)
        return torch.cumsum(xt, dim=self.dim2)
