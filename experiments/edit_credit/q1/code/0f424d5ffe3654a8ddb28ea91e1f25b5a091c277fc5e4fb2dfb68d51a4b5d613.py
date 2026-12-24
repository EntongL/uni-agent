import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nearest_upsample_neg_kernel(
    in_ptr, out_ptr,
    C, Hin, Win, Hout, Wout,
    scale,
    BLOCK_W: tl.constexpr,
):
    # 2D grid over output spatial plane: pid0 = h-major (fast), pid1 = w-minor (slow)
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    b = pid0 // C
    c = pid0 % C
    w_block = pid1

    w = w_block * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = w < Wout
    wi = (w * (Win // scale)).to(tl.int32)

    Hs = Hin * Win
    Os = Hout * Wout

    base_in = b * C * Hs + c * Hs
    base_out = b * C * Os + c * Os

    hw = tl.cdiv(Hout, BLOCK_W)
    for hh in range(0, hw):
        h = hh * BLOCK_W + tl.arange(0, BLOCK_W)
        hmask = (h < Hout) & wmask
        hi = (h * (Hin // scale)).to(tl.int32)

        in_idx = base_in + hi * Win + wi
        out_idx = base_out + h * Wout + w
        vals = tl.load(in_ptr + in_idx, mask=hmask)
        tl.store(out_ptr + out_idx, -vals, mask=hmask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        scale = float(self.scale_factor)
        Hout = int(H * scale)
        Wout = int(W * scale)
        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)

        BLOCK_W = 8
        hw = (Hout + BLOCK_W - 1) // BLOCK_W
        ww = (Wout + BLOCK_W - 1) // BLOCK_W
        grid = (B * C, ww)
        _nearest_upsample_neg_kernel[grid](
            x, out, C, H, W, Hout, Wout, scale,
            BLOCK_W=BLOCK_W,
        )
        return out
