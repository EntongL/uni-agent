import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _idx_probe_kernel(
    dst,
    N, C, Hs, Ws,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    ncol = tl.cdiv(Ws, BLOCK)
    base = pid * ncol

    offs = base + tl.arange(0, BLOCK)
    nchw = tl.where(offs < N * C * Hs * Ws, offs + 1, 0)
    tl.store(dst + offs, nchw, mask=(offs < N * C * Hs * Ws))


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        N, C, H, W = x.shape
        p_left, p_right, p_top, p_bottom = self.pad_width
        Hs = H + p_top + p_bottom
        Ws = W + p_left + p_right

        out = torch.empty((N, C, Hs, Ws), device=x.device, dtype=x.dtype)
        total = N * C * Hs * Ws

        BLOCK = 128
        ncol = triton.cdiv(Ws, BLOCK)
        num_warps = 4

        def _launch():
            grid = (N * C * ncol,)
            _idx_probe_kernel[grid](
                out, N, C, Hs, Ws,
                BLOCK=BLOCK,
                num_warps=num_warps,
            )

        _launch()
        return out.flatten().tolist()
