import torch
import triton
import triton.language as tl


@triton.jit
def _permute_kernel(x_ptr, out_ptr, batch, channels, height, width,
                    ROWS: tl.constexpr, COLS: tl.constexpr):
    # out[b, h, w, c] = x[b, c, h, w]   (permute x, (0, 2, 3, 1))
    pid = tl.program_id(0)
    hw = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    rmask = hw < height
    cmask = cols < width
    mask = rmask[:, None] & cmask[None, :]

    b = pid // (height * width)
    c = (pid // (height * width)) % channels
    bb = pid // (channels * height * width)
    # source (b, c, h, w) -> flat
    src = ((bb * channels + c) * height) * width + hw[:, None] * width + cols[None, :]
    # dest (b, h, w, c) -> flat
    dst = (((bb * height + hw[:, None]) * width) + cols[None, :]) * channels + c
    v = tl.load(x_ptr + src, mask=mask, other=0)
    tl.store(out_ptr + dst, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels),
                          dtype=x.dtype, device=x.device)
        ROWS = 16
        COLS = 16
        grid = (batch * channels, (height + ROWS - 1) // ROWS)
        _permute_kernel[grid](x, out, batch, channels, height, width,
                              ROWS=ROWS, COLS=COLS, num_warps=4)
        return [out]
