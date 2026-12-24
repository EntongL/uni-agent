import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_nearest_kernel(x_ptr, y_ptr,
                             N: tl.constexpr, C: tl.constexpr,
                             H_IN: tl.constexpr, W_IN: tl.constexpr,
                             H_OUT: tl.constexpr, W_OUT: tl.constexpr,
                             SFH: tl.constexpr, SFW: tl.constexpr,
                             BLOCK: tl.constexpr):
    """Nearest-neighbour upsample + negate for contiguous NCHW data.

    out[n,c,ho,wo] = -x[n,c, ho//SFH, wo//SFW]   (floor rule == torch nearest).

    Each program handles one contiguous (n,c) slab of H_OUT*W_OUT consecutive
    out elements; only the spatial (H,W) gather runs in-kernel.  Values are
    returned as -x (nearest upsample followed by negation).
    """
    slab = tl.program_id(0)
    n = slab // C
    c = slab - n * C
    n_off = n * (C * H_OUT * W_OUT)
    c_off = c * (H_OUT * W_OUT)

    r = tl.arange(0, BLOCK)
    rem = r % (H_OUT * W_OUT)
    ho = rem // W_OUT
    wo = rem - ho * W_OUT
    hi = ho // SFH
    wi = wo // SFW

    x_idx = slab * (H_IN * W_IN) + hi * W_IN + wi   # x[n,c,hi,wi]
    y_idx = n_off + c_off + rem                      # y[n,c,ho,wo], (ho,wo)-contiguous
    val = tl.load(x_ptr + x_idx)
    tl.store(y_ptr + y_idx, -val)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H_in, W_in = x.shape
        sf = int(self.scale_factor)
        H_out = H_in * sf
        W_out = W_in * sf
        # Single contiguous fp32 Tensor, exact (N,C,H_out,W_out) shape and the
        # input's device (a scalar device -> clean Tensor, never a list-of-lists).
        y = torch.empty((N, C, H_out, W_out), dtype=x.dtype, device=x.device)
        _upsample_nearest_kernel[(N * C,)](
            x, y,
            N=N, C=C,
            H_IN=H_in, W_IN=W_in, H_OUT=H_out, W_OUT=W_out,
            SFH=sf, SFW=sf,
            BLOCK=H_out * W_out,
        )
        return y
