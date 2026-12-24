import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim0_kernel(
    x_ptr,
    out_ptr,
    M,          # number of rows (accumulation axis length)
    N,          # number of columns
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program handles a tile of columns (BLOCK_N) and sweeps the full
    # accumulation axis (rows) sequentially, since prefix-sum along dim 0 has a
    # strict serial dependency across rows.
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    for i in range(0, M):
        offs_m = i
        x_ptrs = x_ptr + offs_m * N + offs_n
        x_tile = tl.load(x_ptrs, mask=n_mask, other=0.0)
        acc += x_tile
        o_ptrs = out_ptr + offs_m * N + offs_n
        tl.store(o_ptrs, acc, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.identity = nn.Identity()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_N = min(triton.next_power_of_2(N), 128)
        BLOCK_M = 8  # rows swept together inside a masked vector lane group

        # grid: one program per BLOCK_N-column tile.
        grid = (triton.cdiv(N, BLOCK_N),)
        # If BLOCK_N covers whole columns we keep one tile; keep simple serial sweep.
        _cumsum_dim0_kernel[grid](x, out, M, N, BLOCK_M, BLOCK_N)
        return self.identity(out)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
