import torch
import triton
import triton.language as tl


@triton.jit
def _tcs_kernel(X, Out, M: tl.constexpr, N: tl.constexpr,
                BLOCK_N: tl.constexpr):
    # X: (M, N) original rows. Out: (N, M).
    #   out[r, c] = sum_{k<=c} x[k, r]   (cumsum along the length-M axis).
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_k = tl.arange(0, M)
    offs_c = pid_c * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_c = offs_c < N
    xp = X + offs_k[:, None] * N + pid_r
    tile = tl.load(xp, mask=mask_c[None, :], other=0.0)
    acc = tl.cumsum(tile, axis=0)
    row = tl.sum(acc, axis=0)
    op = Out + pid_r * N + offs_c
    tl.store(op, row, mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        if x.dim() == 2 and self.dim1 == 0 and self.dim2 == 1:
            M, N = x.shape
            out = torch.empty((N, M), device=x.device, dtype=x.dtype)
            BN = min(64, triton.next_power_of_2(N))
            _tcs_kernel[(N, triton.cdiv(N, BN))](x, out, M, N, BN)
            return out
        xt = torch.transpose(x, self.dim1, self.dim2)
        return torch.cumsum(xt, dim=self.dim2)
