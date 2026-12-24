import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(X, Out,
                           B, C, H, W,
                           KS, SS,
                           BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0)
    ocw = H // SS
    ocw = tl.where(ocw == 0, 1, ocw)
    ocl = W // SS
    ocl = tl.where(ocl == 0, 1, ocl)
    obc = C * ocw * ocl

    ob = idx // obc
    r1 = idx - ob * obc
    oc = r1 // (ocw * ocl)
    r2 = r1 - oc * (ocw * ocl)
    oh = r2 // ocl
    ow = r2 - oh * ocl

    hi0 = oh * SS
    wi0 = ow * SS

    base = ((ob * C + oc) * H + hi0) * W + wi0
    x00 = tl.load(X + base)
    x01 = tl.load(X + base + 1)
    x10 = tl.load(X + base + W)
    x11 = tl.load(X + base + W + 1)

    x00 = tl.maximum(x00, 0.0)
    x01 = tl.maximum(x01, 0.0)
    x10 = tl.maximum(x10, 0.0)
    x11 = tl.maximum(x11, 0.0)

    avg = (x00 + x01 + x10 + x11) * 0.25

    ob_out = B * C * ocw * ocl
    obc_out = C * ocw * ocl
    ob_out_idx = (ob * obc_out + oc * (ocw * ocl) + oh * ocl + ow)
    tl.store(Out + ob_out_idx, avg)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        KS = 2
        SS = 2
        H_out = (H - KS) // SS + 1
        W_out = (W - KS) // SS + 1
        out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)
        N = B * C * H_out * W_out
        if N > 0:
            _relu_avgpool2d_kernel[(N,)](x, out, B, C, H, W, KS, SS, BLOCK_SIZE=1)
        return out
