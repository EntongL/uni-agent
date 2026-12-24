import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_mean_kernel(X, OUT,
                            HW, C,
                            NEG_SLOPE,
                            TS: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_stile = tl.program_id(1)
    sp_off = tl.arange(0, TS)
    sp_idx = pid_stile * TS + sp_off
    mask_s = sp_idx < HW
    plane_b_base = pid_b * C * HW
    acc = tl.zeros((TS,), dtype=X.dtype.element_ty)
    for c in tl.range(C):
        offs = plane_b_base + c * HW + sp_idx
        xval = tl.load(X + offs, mask=mask_s, other=0.)
        xlr = tl.where(xval > 0, xval, xval * NEG_SLOPE)
        acc += xlr
    acc = acc / C
    out_offs = pid_b * HW + sp_idx
    tl.store(OUT + out_offs, acc, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, input_channels):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        NEG_SLOPE = 0.01
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        TS = 1024
        stiles_per = (HW + TS - 1) // TS
        grid = (B, stiles_per)
        _leaky_relu_mean_kernel[grid](x, out, HW, C, NEG_SLOPE, TS=TS)
        return out
