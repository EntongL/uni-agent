import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_cumsum_kernel(
    X, Out,
    N,           # input rows (M)
    W,           # input cols (K)
    R,           # repeats
    BLOCK_N: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # 2D grid: pid_n -> row, pid_w -> col-block.
    # out[n, j] = sum_{i<=n} x[i, j // R]
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)

    offs_n = tl.arange(0, BLOCK_N)
    offs_w = tl.arange(0, BLOCK_W)

    src_w = (pid_w * BLOCK_W + offs_w) // R
    src_mask = (pid_w * BLOCK_W + offs_w) < W * R

    acc = tl.zeros((BLOCK_N, BLOCK_W), dtype=Out.dtype.element_ty)
    for i in range(0, pid_n + 1):
        xptr = X + i * W + src_w
        xv = tl.load(xptr, mask=src_mask, other=0.0)
        acc += xv[None, :]

    out_offs = pid_w * BLOCK_W + offs_w
    optr = Out + pid_n * (W * R) + out_offs
    tl.store(optr, acc, mask=src_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        M, K = x.shape
        R = self.repeats
        Nout = M * R
        out = torch.empty((M, Nout), dtype=x.dtype, device=x.device)

        BLOCK_N = 16
        BLOCK_W = 32

        grid = (M, triton.cdiv(Nout, BLOCK_W))
        _ri_cumsum_kernel[grid](
            x, out,
            M, K, R,
            BLOCK_N=BLOCK_N,
            BLOCK_W=BLOCK_W,
        )
        return out
