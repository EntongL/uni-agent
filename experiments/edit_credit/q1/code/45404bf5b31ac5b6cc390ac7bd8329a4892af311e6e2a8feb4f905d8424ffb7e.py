import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr,
                        B, C, H, W,
                        N, BLOCK_C: tl.constexpr,
                        BLOCK_P: tl.constexpr):
    HW = H * W
    # loop over tiles of output positions
    for p0 in range(0, N, BLOCK_P):
        p = p0 + tl.arange(0, BLOCK_P)
        p_mask = p < N
        b = p // HW
        rem = p % HW
        h = rem // W
        w = rem % W

        # base offset for element [b, 0, h, w]
        base = b * (C * HW) + h * W + w  # [BLOCK_P]
        c_off = tl.arange(0, BLOCK_C)    # [BLOCK_C]
        cmask = c_off < C

        # vals [BLOCK_P, BLOCK_C]: element [b, c, h, w]
        # offs = base[:,None] + c_off[None,:]*HW
        offs = base[:, None] + c_off[None, :] * HW
        vals = tl.load(x_ptr + offs, mask=p_mask[:, None] & cmask[None, :],
                       other=float("-inf"))

        max_val = tl.max(vals, axis=1)
        eq = (vals == max_val[:, None]) & (cmask[None, :]) & (p_mask[:, None])
        idx = tl.where(eq, c_off[None, :], C)
        arg = tl.min(idx, axis=1)  # first max index per position

        arg_f = arg.to(tl.float32)
        pi = 3.14159265358979323846
        t = pi * arg_f
        s = tl.sin(t) / t
        s = tl.where(arg_f == 0.0, 1.0, s)

        out_off = p
        tl.store(out_ptr + out_off, s, mask=p_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.float32)
        N = B * H * W
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_P = 256
        grid = (triton.cdiv(N, BLOCK_P),)
        _argmax_sinc_kernel[grid](x, out, B, C, H, W, N,
                                  BLOCK_C=BLOCK_C, BLOCK_P=BLOCK_P)
        return out
