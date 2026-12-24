import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr,
                        B, C, H, W,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    hh = tl.program_id(1)
    ww = tl.program_id(2)

    row_offs = hh * BLOCK_H + tl.arange(0, BLOCK_H)
    col_offs = ww * BLOCK_W + tl.arange(0, BLOCK_W)
    mask2 = (row_offs[:, None] < H) & (col_offs[None, :] < W)

    HW = H * W
    lin = b * C * HW + (row_offs[:, None] * W + col_offs[None, :])

    best = tl.full((BLOCK_H, BLOCK_W), float("-inf"), tl.float32)
    best_idx = tl.zeros((BLOCK_H, BLOCK_W), tl.int32)
    for c in tl.static_range(C):
        v = tl.load(x_ptr + lin + c * HW, mask=mask2, other=float("-inf"))
        better = v > best
        best = tl.where(better, v, best)
        best_idx = tl.where(better, c, best_idx)

    xf = tl.cast(best_idx, tl.float32)
    PI = 3.14159265358979323846
    res = tl.where(xf == 0.0, 1.0, tl.sin(PI * xf) / (PI * xf))

    optr = out_ptr + b * HW + (row_offs[:, None] * W + col_offs[None, :])
    tl.store(optr, res, mask=mask2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _argmax_sinc_kernel[grid](x, out, B, C, H, W,
                                  BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
