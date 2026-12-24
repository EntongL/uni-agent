import torch
import triton
import triton.language as tl


@triton.jit
def _amax_floor_kernel(X, OUT,
                       B, C, H, W,
                       BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_bc = tl.program_id(0)
    b = pid_bc // C
    c = pid_bc % C

    base = X + (b * C + c) * H * W
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)

    amax = tl.full((BLOCK_H, BLOCK_W), float("-inf"), dtype=X.dtype.element_ty)
    for h0 in range(0, H, BLOCK_H):
        for w0 in range(0, W, BLOCK_W):
            ptrs = base + (h0 + offs_h)[:, None] * W + (w0 + offs_w)[None, :]
            x = tl.load(ptrs, mask=mask, other=float("-inf"))
            amax = tl.maximum(amax, x)

    amax = tl.max(amax)
    floored = tl.floor(amax)

    out_ptr = OUT + (b * C + c)
    tl.store(out_ptr, floored)


def _amax_floor(x):
    x = x.contiguous()
    B, C, H, W = x.shape
    out = torch.empty((B, C), device=x.device, dtype=x.dtype)
    BLOCK_H = 32
    BLOCK_W = 32
    grid = (B * C,)
    _amax_floor_kernel[grid](x, out, B, C, H, W,
                             BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _amax_floor(x)
