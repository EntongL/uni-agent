import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(X, Y, C, H, W, H2, BLOCK_SIZE: tl.constexpr):
    # One program per (n, c) channel: loop over all pooled rows.
    pid = tl.program_id(0)
    c = pid % C
    n = pid // C

    base = X + (n * C + c) * H * W
    out_base = Y + (n * C + c) * H2 * (W // 2)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < (W // 2)

    for r in tl.range(0, H2):
        row_in = base + (2 * r) * W + offs * 2
        x00 = tl.load(row_in, mask=mask)
        x01 = tl.load(row_in + 1, mask=mask)
        x10 = tl.load(row_in + W, mask=mask)
        x11 = tl.load(row_in + W + 1, mask=mask)
        m = tl.maximum(tl.maximum(x00, x01), tl.maximum(x10, x11))
        tl.store(out_base + r * (W // 2) + offs, m, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        h2, w2 = h // 2, w // 2
        y = torch.empty((n, c, h2, w2), device=x.device, dtype=x.dtype)
        grid = (n * c,)
        _maxpool2d_kernel[grid](x, y, c, h, w, h2, BLOCK_SIZE=w)
        return y
