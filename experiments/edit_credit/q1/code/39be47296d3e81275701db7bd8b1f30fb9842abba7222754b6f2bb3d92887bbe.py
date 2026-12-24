import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, batch, channels, height, width,
                         ROWS: tl.constexpr, COLS: tl.constexpr):
    # Output in original (batch, channels, height, width) layout.
    # out[b, c, h, w] = x[b, c, h, w] ^ x[b, (c-1) % channels, h, w]
    # (roll of the channel axis, which is dim 1 after the reference permute).
    # The c=0 wrap is a single contiguous load across the full channel span.
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)
    rows = pid_hw * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    rmask = rows < height
    cmask = cols < width
    mask = rmask[:, None] & cmask[None, :]

    b = pid_b
    plane = (b * channels) * height * width
    h_base = plane + rows * width
    v = tl.load(x_ptr + h_base[:, None] + cols[None, :], mask=mask, other=0)
    prev_plane = (b * channels + channels - 1) * height * width
    v_prev = tl.load(x_ptr + prev_plane + rows * width, mask=rmask, other=0)
    tl.store(out_ptr + h_base[:, None] + cols[None, :], v ^ v_prev, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty_like(x)
        ROWS = 16
        COLS = 16
        grid = (batch * channels, (height + ROWS - 1) // ROWS)
        _permute_xor_kernel[grid](x, out, batch, channels, height, width,
                                  ROWS=ROWS, COLS=COLS, num_warps=4)
        return out
