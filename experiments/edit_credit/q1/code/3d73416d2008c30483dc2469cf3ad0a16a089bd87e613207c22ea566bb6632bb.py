import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_to1_unsqueeze_kernel(
    x_ptr,
    out_ptr,
    in_channels, width,
    inv_width,
    ROWS_PER_PROG: tl.constexpr,
    TILE_W: tl.constexpr,
):
    pb = tl.program_id(0)
    row0 = pb * ROWS_PER_PROG
    offs_r = tl.arange(0, ROWS_PER_PROG)
    rows = row0 + offs_r                        # global row index (b*in_channels + c)

    offs_w = tl.arange(0, TILE_W)
    row_base = x_ptr + rows[:, None] * width
    acc2d = tl.zeros((ROWS_PER_PROG, TILE_W), dtype=x_ptr.dtype.element_ty)
    for start in tl.range(0, width, TILE_W):
        cols = start + offs_w
        acc2d += tl.load(row_base + cols[None, :], mask=(cols[None, :] < width), other=0.0)
    mean_vec = tl.sum(acc2d, axis=1) * inv_width   # shape (ROWS_PER_PROG,)

    ob = rows // in_channels
    oc = rows % in_channels
    optr2d = out_ptr + (ob * in_channels + oc)
    tl.store(optr2d, mean_vec)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, width = x.shape
        total_rows = batch_size * in_channels
        out = torch.empty((batch_size, in_channels, 1, 1), device=x.device, dtype=x.dtype)

        ROWS_PER_PROG = 8
        TILE_W = int(triton.next_power_of_2(width))
        nprog = (total_rows + ROWS_PER_PROG - 1) // ROWS_PER_PROG
        _adaptive_avg_pool1d_to1_unsqueeze_kernel[(nprog,)](
            x, out, in_channels, width, 1.0 / width,
            ROWS_PER_PROG=ROWS_PER_PROG, TILE_W=TILE_W,
        )
        return out
