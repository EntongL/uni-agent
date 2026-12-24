import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(Xp, Op,
                        B, C, H, W,
                        BLOCK: tl.constexpr):
    h = tl.program_id(0)
    bw = tl.program_id(1)          # b * W + w
    b = bw // W
    w = bw % W

    base = b * (C * H * W) + h * W + w
    off = tl.arange(0, BLOCK)
    mask = off < C

    # load the C channel values at this (b,h,w) in fp32 (native, exact argmax)
    vals = tl.load(Xp + base + off * (H * W), mask=mask, other=float("-inf"))

    best = tl.max(vals, 0)
    # smallest index achieving best (matches torch.argmax first-max rule)
    eq = (vals == best) & mask
    idx = tl.where(eq, off, C)
    argmax = tl.min(idx, 0)

    # sinc(x) = sin(pi*x)/(pi*x), sinc(0)=1; exact for integer argmax values in fp32
    pi = tl.constexpr(3.141592653589793)
    ang = argmax.to(tl.float32) * pi
    num = tl.sin(ang)
    sinc = tl.where(argmax == 0, 1.0, num / ang)

    tl.store(Op + b * (H * W) + h * W + w, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(max(1, C))
        grid = (H, B * W)
        _argmax_sinc_kernel[grid](x, out, B, C, H, W, BLOCK=BLOCK)
        return out
