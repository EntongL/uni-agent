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
    # Each program handles ONE output row (b, c, h); h is scalar, w is 1D.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    h = pid0  # scalar output row index
    b = pid1 // C
    c = pid1 % C

    h_in = (h * (Hin // scale)).to(tl.int32)  # scalar

    w = pid2 * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = w < Wout
    w_in = (w * (Win // scale)).to(tl.int32)

    in_base = (b * C + c) * (Hin * Win) + h_in * Win
    out_base = (b * C + c) * (Hout * Wout) + h * Wout

    vals = tl.load(in_ptr + in_base + w_in, mask=wmask)
    tl.store(out_ptr + out_base + w, -vals, mask=wmask)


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

        BLOCK_W = 64
        ww = (Wout + BLOCK_W - 1) // BLOCK_W
        grid = (Hout, B * C, ww)
        _nearest_upsample_neg_kernel[grid](
            x, out, C, H, W, Hout, Wout, scale,
            BLOCK_W=BLOCK_W,
        )
        return out
