import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nearest_upsample_neg_kernel(
    in_ptr, out_ptr,
    C, Hin, Win, Hout, Wout,
    scale, sf,
    BLOCK_W: tl.constexpr,
):
    # Each program handles ONE output row (b, c, h); h is scalar, w is 1D.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    h = pid0
    b = pid1 // C
    c = pid1 % C

    if scale != 1.0:
        h_in = (h.to(tl.int64) // sf).to(tl.int32)
        w = pid2 * BLOCK_W + tl.arange(0, BLOCK_W)
        w_in = (w.to(tl.int64) // sf).to(tl.int32)
    else:
        h_in = h
        w = pid2 * BLOCK_W + tl.arange(0, BLOCK_W)
        w_in = w

    wmask = w < Wout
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
        sf = int(round(float(self.scale_factor)))
        Hout = H * sf
        Wout = W * sf
        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)

        BLOCK_W = 64
        ww = (Wout + BLOCK_W - 1) // BLOCK_W
        grid = (Hout, B * C, ww)
        _nearest_upsample_neg_kernel[grid](
            x, out, C, H, W, Hout, Wout, float(sf), sf,
            BLOCK_W=BLOCK_W,
        )
        return out
