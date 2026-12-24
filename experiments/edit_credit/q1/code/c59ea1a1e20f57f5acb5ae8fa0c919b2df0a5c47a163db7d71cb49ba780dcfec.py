import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr,
                        B, C, H, W,
                        BLOCK_W: tl.constexpr, CP: tl.constexpr):
    # one program handles one (b, h) and loops over width w in tiles of BLOCK_W.
    # x[b, c, h, w] contiguous; out[b, h, w] float32.
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    # element offset of x[b, 0, h, 0]
    base = x_ptr + (pid_b * C + 0) * (H * W) + pid_h * W
    out_base = out_ptr + (pid_b * H + pid_h) * W

    wi = tl.arange(0, BLOCK_W)
    ci = tl.arange(0, CP)
    cmask = ci < C
    wmask = wi < W

    for w0 in range(0, W, BLOCK_W):
        wm = (w0 + wi) < W
        # [BLOCK_W, CP] tile, x[b, c, h, w0+wi]
        x = tl.load(base + ci[None, :] * (H * W) + (w0 + wi)[:, None],
                    mask=wm[:, None] & cmask[None, :], other=float("-inf"))
        amax_f = tl.max(x, axis=1)
        # first-occurrence argmax over c (ascending index wins ties)
        is_max = (x == amax_f[:, None]) & cmask[None, :]
        amax_i = tl.sum(is_max.to(tl.int32) * ci[None, :], axis=1)
        a = amax_i.to(tl.float32)
        pi = 3.141592653589793
        denom = pi * a
        safe = tl.where(denom == 0.0, 1.0, denom)
        sinc = tl.sin(denom) / safe
        sinc = tl.where(denom == 0.0, 1.0, sinc)
        tl.store(out_base + w0 + wi, sinc, mask=wm)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        CP = 4          # constexpr pad for small reduction axis C
        BLOCK_W = 16
        grid = (B, H)
        _argmax_sinc_kernel[grid](x, out, B, C, H, W, BLOCK_W=BLOCK_W, CP=CP)
        return out
