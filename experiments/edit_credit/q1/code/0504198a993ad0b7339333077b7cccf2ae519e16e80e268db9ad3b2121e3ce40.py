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
    padH, padW,
    strideH, strideW,
    NH, NW,
    K2,
    NUMEL,
    C_NH_NW, NH_NW,
    C_K2_NHNW,
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK_SIZE
    off = base + tl.arange(0, BLOCK_SIZE)
    m = off < NUMEL
    idx = tl.where(m, off, 0)

    b = idx // C_NH_NW
    rem1 = idx - b * C_NH_NW
    c = rem1 // NH_NW
    rem2 = rem1 - c * NH_NW
    h = rem2 // W
    w = rem2 - h * W

    xval = tl.load(x_ptr + off, mask=m, other=0.0)
    val = tl.maximum(xval, 0.0)

    ok = (
        (h * strideH + (kH - 1) * dilH + 1 <= H) &
        (w * strideW + (kW - 1) * dilW + 1 <= W)
    )
    valid = m & ok

    p = h // strideH
    q = w // strideW
    hr = h - p * strideH
    wr = w - q * strideW

    k2 = hr * kW + wr

    out_off = (
        b * C_K2_NHNW +
        (c * K2 + k2) * NH_NW +
        p * NW +
        q
    )

    tl.store(out_ptr + out_off, val, mask=valid)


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

        out = torch.empty((B, C_K2, NHNW), device=x.device, dtype=x.dtype)

        numel = int(x.numel())
        BLOCK_SIZE = 256
        total_blocks = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (total_blocks,)

        _relu_unfold_kernel[grid](
            x, out,
            C, H, W,
            kH, kW,
            dilH, dilW,
            padH, padW,
            strideH, strideW,
            NH, NW,
            K2,
            numel,
            C * NHNW, NHNW,
            C_K2 * NHNW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


if __name__ == "__main__":
    pass
