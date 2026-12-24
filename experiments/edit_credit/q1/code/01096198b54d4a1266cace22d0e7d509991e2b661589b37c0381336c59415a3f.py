import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    kH, kW,
    dilH, dilW,
    strideH, strideW,
    NH, NW,
    K2,
    C_NH_NW, NH_NW,
    C_K2_NHNW,
    BW,
    BH,
    BH_NW,
    NW_TOT,
    BLOCK_SIZE: tl.constexpr,
):
    c = tl.program_id(0)
    h0 = tl.program_id(1)

    h = h0 * BH + tl.arange(0, BH)[:, None]
    w = tl.arange(0, BW)[None, :]

    valid_w = w < W
    valid_h = h < H
    valid = valid_h & valid_w

    # ---- read x[b,c,h,w] (b=0) : linear c*NH_NW + h*W + w ----
    x_off = c * NH_NW + h * W + w
    xv = tl.load(x_ptr + x_off, mask=valid, other=0.0)
    xv = tl.maximum(xv, 0.0)

    ok = (h * strideH + (kH - 1) * dilH + 1 <= H) & (w * strideW + (kW - 1) * dilW + 1 <= W)
    msk = valid & ok

    p = h // strideH
    q = w // strideW
    hr = h - p * strideH
    wr = w - q * strideW
    k2 = hr * kW + wr

    # ---- write out[b,c*K2+k2, p*NW+q] (b=0) ----
    out_off = (c * K2 + k2) * NH_NW + p * NW + q
    tl.store(out_ptr + out_off, xv, mask=msk)


@triton.jit
def _zero_kernel(out_ptr, NROW, C_K2_NHNW, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    offs = r * C_K2_NHNW + tl.arange(0, BLOCK_SIZE)
    m = tl.arange(0, BLOCK_SIZE) < C_K2_NHNW
    tl.store(out_ptr + offs, 0.0, mask=m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        kH = kW = int(self.kernel_size)
        dilH = dilW = int(self.dilation)
        padH = padW = int(self.padding)
        strideH = strideW = int(self.stride)

        NH = (H + 2 * padH - dilH * (kH - 1) - 1) // strideH + 1
        NW = (W + 2 * padW - dilW * (kW - 1) - 1) // strideW + 1

        K2 = kH * kW
        C_K2 = C * K2
        NHNW = NH * NW
        NH_NW = NH * W
        C_NH_NW = C * NH_NW
        C_K2_NHNW = C_K2 * NHNW

        out = torch.empty((B, C_K2, NHNW), device=x.device, dtype=x.dtype)

        BW = triton.next_power_of_2(W)
        BH = 32
        NHB = (H + BH - 1) // BH
        grid = (C, NHB)
        for b in range(B):
            xb = x[b]
            ob = out[b]
            _relu_unfold_kernel[grid](
                xb, ob,
                C, H, W,
                kH, kW,
                dilH, dilW,
                strideH, strideW,
                NH, NW,
                K2,
                C_NH_NW, NH_NW,
                C_K2_NHNW,
                BW, BH, BH * W, NW * NW,
                BLOCK_SIZE=BW,
            )
        return out


if __name__ == "__main__":
    pass
