import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, out_ptr, C, H, W, kH, kW, sh, sw, ph, pw, dh, dw, Ho, Wo, N,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    numel = N * C * kH * kW * Ho * Wo
    mask = offs < numel
    # decompose flat out index -> (b, c, kh, kw, ho, wo)
    wo = offs % Wo
    t = offs // Wo
    ho = t % Ho
    t = t // Ho
    kw = t % kW
    t = t // kW
    kh = t % kH
    t = t // kH
    c = t % C
    b = t // C
    # input element index (b, c, ho, wo)
    in_idx = b * (C * H * W) + c * (H * W) + ho * W + wo
    xv = tl.load(x_ptr + in_idx, mask=mask)
    tl.store(out_ptr + offs, tl.math.tanh(xv), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels: int, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        kH = kW = self.kernel_size
        sh = sw = self.stride
        ph = pw = self.padding
        dh = dw = self.dilation
        Ho = (H + 2 * ph - dh * (kH - 1) - 1) // sh + 1
        Wo = (W + 2 * pw - dw * (kW - 1) - 1) // sw + 1
        out = torch.empty((N, C * kH * kW, Ho * Wo), dtype=x.dtype, device=x.device)
        numel = N * C * kH * kW * Ho * Wo
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _diag_kernel[grid](x, out, C, H, W, kH, kW, sh, sw, ph, pw, dh, dw, Ho, Wo, N, BLOCK=BLOCK)
        return out
