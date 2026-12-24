import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(XP, Y,
                        B: tl.constexpr,
                        C: tl.constexpr,
                        H: tl.constexpr,
                        W: tl.constexpr,
                        BLOCK_W: tl.constexpr):
    # one program = one (batch, h, w) output element.
    # x is the contiguous [B, C, H, W] input; reduce the channel dim (size C,
    # a power of two) to a per-channel tl.max, then take argmax over channels.
    # torch.argmax returns the first (lowest) index on ties; with strictly-greater
    # comparison the max of equal values stays at the smallest channel -> matches.
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    ci = tl.arange(0, C)                      # [C]
    offs_w = tl.arange(0, BLOCK_W)            # [BLOCK_W]
    wm = offs_w < W                           # [BLOCK_W]

    base = ((b * C + 0) * H + h) * W + w      # element (b,0,h,w)
    vals = tl.load(XP + base + ci[:, None] * (H * W) + offs_w[None, :],
                   mask=wm[None, :], other=float('-inf'))   # [C, BLOCK_W]

    cm = tl.max(vals, axis=1)                 # [C]  per-channel max over width
    bi = tl.argmax(cm, axis=0)                # scalar argmax over channels
    best = tl.max(cm)                         # scalar channel-max

    pi = 3.14159265358979323846264338327950288
    sa = tl.sin(pi * best)
    denom = pi * bi.to(tl.float32)
    s = tl.where(bi == 0, 1.0, sa / denom)    # sinc(best) = sin(pi*i)/(pi*i)

    tl.store(Y + (b * H + h) * W + w, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        BLOCK_W = triton.next_power_of_2(W)
        x = x.contiguous()
        y = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        _argmax_sinc_kernel[(B, H, W)](x, y, B=B, C=C, H=H, W=W, BLOCK_W=BLOCK_W)
        return y
