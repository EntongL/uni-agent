import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(Xp, Op,
                        B, C, H, W,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    h = pid // W
    b = (pid - h * W) // H
    w = pid % W

    base = b * (C * H * W) + h * W + w
    off = tl.arange(0, BLOCK)
    mask = off < C

    # load the C channel values at this (b,h,w), fp64 for faithful argmax/sinc
    vals = tl.load(Xp + base + off * (H * W), mask=mask, other=float("-inf")).to(tl.float64)

    best = tl.max(vals, 0)
    # smallest index achieving best (matches torch.argmax first-max rule)
    eq = (vals == best) & mask
    idx = tl.where(eq, off, C)
    argmax = tl.min(idx, 0)

    argf = argmax.to(tl.float64)
    pi = tl.constexpr(3.14159265358979323846264338327950288419716939937510)
    ang = argf * pi
    num = tl.sin(ang)
    den = ang
    sinc = tl.where(argf == 0.0, 1.0, num / den)

    tl.store(Op + b * (H * W) + h * W + w, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float64)
        BLOCK = triton.next_power_of_2(max(1, C))
        grid = (B * H * W,)
        _argmax_sinc_kernel[grid](x, out, B, C, H, W, BLOCK=BLOCK)
        return out
