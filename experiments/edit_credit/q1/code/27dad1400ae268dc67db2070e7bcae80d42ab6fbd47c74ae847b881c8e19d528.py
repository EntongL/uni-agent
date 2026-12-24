import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    X, OUT,
    B, C, H, W,
    outH, outW,
    kH, kW, dH, dW, pH, pW, sH, sW,
    CROW: tl.constexpr,
):
    # grid = (outH, outW).  Each program owns one output spatial cell (oh,ow) and
    # loops over all batches, computing for every b:
    #   out[b, oh, ow] = torch.prod(F.unfold(x)[b, :, oh, ow], dim=1)
    # Per (dh,dw) tap: load the C-channel vector of input row (base_r+dh*dH) at
    # window column (base_c+dw*dW), reduce by prod over C, multiply into the
    # running window product.  The full (dh,dw,c) factor multiset is exactly the
    # reference unfold window, so the product equals torch.prod of it; each tap
    # element is loaded exactly once (a tap is one input row x one window col,
    # with the C channels as distinct rows of the input plane).  Zero-fill
    # (other=0) forces any out-of-bounds tap element to 0.0, matching the
    # reference zero-padding for border windows.

    pid_oh = tl.program_id(0)
    pid_ow = tl.program_id(1)

    base_r = pid_oh * sH - pH
    base_c = pid_ow * sW - pW

    chv = tl.arange(0, CROW)            # (CROW,) channel axis (CROW >= C)

    for b in range(B):
        win = 1.0
        for dhi in range(kH):
            rrow = base_r + dhi * dH
            row_ok = (rrow >= 0) & (rrow < H)
            for dwi in range(kW):
                col0 = base_c + dwi * dW
                col_ok = (col0 >= 0) & (col0 < W)
                # C-channel vector at input (rrow, col0): shape (CROW,)
                ptrs = X + b * (C * H * W) \
                       + chv * (H * W) \
                       + rrow * W + col0
                mask = (chv < C) & row_ok & col_ok
                cv = tl.load(ptrs, mask=mask, other=0.0)   # (CROW,)
                tapc = tl.prod(cv, axis=0)                 # scalar
                win = win * tapc
        optr = OUT + b * (outH * outW) + pid_oh * outW + pid_ow
        tl.store(optr, win)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kH, kW = self.kernel_size
        dH, dW = self.dilation
        pH, pW = self.padding
        sH, sW = self.stride
        B, C, H, W = x.shape
        outH = (H + 2 * pH - dH * (kH - 1) - 1) // sH + 1
        outW = (W + 2 * pW - dW * (kW - 1) - 1) // sW + 1
        dev = x.device
        out = torch.empty((B, outH, outW), dtype=x.dtype, device=dev)
        # total programs = outH*outW (<= 65535 for this config); B looped inside.
        _unfold_prod_kernel[(outH, outW)](
            x, out, B, C, H, W, outH, outW,
            kH, kW, dH, dW, pH, pW, sH, sW, CROW=C)
        return out
