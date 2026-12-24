import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr,
    out_ptr,
    N,
    C,
    H,
    W,
    OH,
    OW,
    BLOCK_OW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)

    base = x_ptr + pid_n * C * H * W + pid_c * H * W
    out_base = out_ptr + pid_n * C * OH * OW + pid_c * OH * OW

    # Load a (2, BLOCK_OW) tile covering the 2x2 window for every output column.
    # OW is a power of two (W even), so the tile is exactly full and in-bounds.
    r = tl.arange(0, 2)
    w = tl.arange(0, BLOCK_OW)

    in_r = pid_oh * 2 + r
    in_c = 2 * w

    tile = tl.load(base + in_r[:, None] * W + in_c[None, :])

    # Reduce the 2x2 window to (BLOCK_OW,): max over the 2 rows.
    res = tl.max(tile, axis=0)

    out_addr = out_base + pid_oh * OW + w
    tl.store(out_addr, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_OW = triton.next_power_of_2(OW)

        grid = (N, C, OH)
        _maxpool2d_kernel[grid](
            x,
            out,
            N,
            C,
            H,
            W,
            OH,
            OW,
            BLOCK_OW=BLOCK_OW,
        )
        return out
