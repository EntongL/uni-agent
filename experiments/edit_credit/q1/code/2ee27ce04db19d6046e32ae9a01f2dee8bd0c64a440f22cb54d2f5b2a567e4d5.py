import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_read_kernel(x_ptr, out_ptr,
                             N, C, H, W,
                             KS, D, S, P,
                             Ho, Wo,
                             total,
                             BLOCK: tl.constexpr):
    # F.unfold(F.relu(x), kernel_size, dilation, padding, stride)
    #   [n, c, i, j, h, w] == F.pad(relu(x), P)[n, c, S*h - P + D*i, S*w - P + D*j]
    # has contiguous linear index
    #   lin = ((((n*C + c)*KS + i)*KS + j)*Ho + h)*Wo + w
    # over output shape [N, C*KS*KS, Ho*Wo].  x is contiguous NCHW with
    #   x[n, c, y, xx] at x_ptr + ((n*C + c)*H + y)*W + xx.
    # Each thread recovers (n, c, i, j, h, w) from the linear id via integer
    # division / modulo, bounds-checks the tap against the padded window,
    # loads relu(x) with one pointer load (zero when outside the source),
    # and stores it at the same linear id.  No reshape / transpose / copy.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    lin = offs
    inb = lin < total

    # decompose linear index -> (n, c, i, j, h, w)
    w = lin % Wo
    tmp = lin // Wo
    h = tmp % Ho
    tmp = tmp // Ho
    j = tmp % KS
    tmp = tmp // KS
    i = tmp % KS
    tmp = tmp // KS
    c = tmp % C
    n = tmp // C

    # spatial position of the (i, j) tap inside the unpadded source plane
    src_y = S * h - P + D * i
    src_x = S * w - P + D * j
    inx = inb & (src_y >= 0) & (src_y < H) & (src_x >= 0) & (src_x < W)

    base = (n * C + c) * H * W
    v = tl.load(x_ptr + base + src_y * W + src_x, mask=inx, other=0.0)
    v = tl.maximum(v, 0.0)

    tl.store(out_ptr + lin, v, mask=inb)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        N, C, H, W = x.shape
        KS = self.kernel_size
        D = self.dilation
        S = self.stride
        P = self.padding
        Ho = (H + 2 * P - D * (KS - 1) - 1) // S + 1
        Wo = (W + 2 * P - D * (KS - 1) - 1) // S + 1

        out = torch.empty(N * C * KS * KS * Ho * Wo, dtype=x.dtype, device=x.device)
        total = N * C * KS * KS * Ho * Wo
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _relu_unfold_read_kernel[grid](
            x, out,
            N, C, H, W,
            KS, D, S, P,
            Ho, Wo,
            total,
            BLOCK=BLOCK,
        )
        return out.reshape(N, C * KS * KS, Ho * Wo)
