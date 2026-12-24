import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(X, Y, C, H, W, HW, BLOCK_SIZE: tl.constexpr):
    # One program per (n, c) row-pair: compute the pooled row of length W/2.
    pid = tl.program_id(0)
    c = pid % C
    n = pid // C

    base = X + (n * C + c) * H * W
    out_base = Y + (n * C + c) * (H // 2) * (W // 2)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < (W // 2)

    # 2x2 pooling window with stride 2
    x00 = tl.load(base + offs * 2, mask=mask)
    x01 = tl.load(base + offs * 2 + 1, mask=mask)
    x10 = tl.load(base + offs * 2 + W, mask=mask)
    x11 = tl.load(base + offs * 2 + W + 1, mask=mask)

    m = tl.maximum(tl.maximum(x00, x01), tl.maximum(x10, x11))
    tl.store(out_base + offs, m, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        y = torch.empty((n, c, h // 2, w // 2), device=x.device, dtype=x.dtype)
        grid = (n * c,)
        _maxpool2d_kernel[grid](x, y, c, h, w, w, BLOCK_SIZE=w)
        return y
