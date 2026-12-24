import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_channel(x_ptr, w_ptr, out_ptr, N, C, H, W,
                        BC: tl.constexpr):
    # One program per (n, h, w) pixel.  Tile = contiguous C-channel vector (stride 1).
    # Normalizes across the C channel dim (dim=1) of an NCHW tensor.
    pid = tl.program_id(0)
    n = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    HW = H * W
    # NCHW base for this pixel (no c): n*C*HW + h*W + w   (each term < 2^31)
    base = n * C * HW + h * W + w

    bc = tl.arange(0, BC)  # == C, contiguous stride-1 vector
    off = base + bc
    xv = tl.load(x_ptr + off)
    wv = tl.load(w_ptr + bc)  # per-channel slope (C == BC, no mask)

    prelu = tl.where(xv > 0.0, xv, wv * xv)
    ss = tl.sum(prelu * prelu) + 1e-12
    out = prelu * tl.rsqrt(ss)
    tl.store(out_ptr + off, out)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        w = self.prelu.weight
        if w.numel() == 1:
            w = w.expand(C).contiguous()
        BC = C
        grid = (N * H * W,)
        _prelu_norm_channel[grid](x, w, out, N, C, H, W, BC=BC)
        return out
