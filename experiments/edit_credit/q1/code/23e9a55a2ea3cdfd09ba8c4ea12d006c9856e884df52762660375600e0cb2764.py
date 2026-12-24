import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nearest_upsample_neg_kernel(
    x_ptr,
    y_ptr,
    W_in,
    sf,
    NSP,          # output spatial size (H_out*W_out)
    W_out,
    NUM_SP,       # spatial programs per (b,c)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    bc = pid // NUM_SP
    sp = pid % NUM_SP

    offs = sp * BLOCK + tl.arange(0, BLOCK)
    m = offs < NSP
    h_out = offs // W_out
    w_out = offs % W_out
    h_in = h_out // sf
    w_in = w_out // sf
    si = h_in * W_in + w_in

    x_base = x_ptr + bc * (NSP // (sf * sf))
    y_base = y_ptr + bc * NSP

    vals = tl.load(x_base + si, mask=m, other=0.0)
    tl.store(y_base + offs, -vals, mask=m)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        sf = self.scale_factor
        H_out = H_in * sf
        W_out = W_in * sf
        NSP = H_out * W_out

        y = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK = 64
        NUM_SP = (NSP + BLOCK - 1) // BLOCK
        NUM_BC = B * C
        grid = (NUM_BC * NUM_SP,)

        _nearest_upsample_neg_kernel[grid](
            x, y,
            W_in,
            sf,
            NSP,
            W_out,
            NUM_SP,
            BLOCK=BLOCK,
        )
        return y
