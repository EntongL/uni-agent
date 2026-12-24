import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, M, N, diagonal,
                           BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    mask = (rows < M)[:, None] & (cols < N)[None, :]
    vals = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
    # triu: keep where col - row >= diagonal
    keep = (cols[None, :] - rows[:, None]) >= diagonal
    result = tl.where(keep & mask, vals, 0.0)
    # torch.remainder(x, 3) = x - 3 * floor(x / 3), result in [0, 3)
    result = result - 3.0 * tl.math.floor(result / 3.0)
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BM, BN = 32, 32
        grid = (M // BM, N // BN)
        _triu_remainder_kernel[grid](x, out, M, N, self.diagonal,
                                     BM=BM, BN=BN)
        return out
