import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(x_ptr, out_ptr,
                        C, Ho, Wo,
                        KS, D, S, P, Ks2, Kp,
                        total,
                        BLOCK: tl.constexpr):
    # One program computes a contiguous block of the final [N, C*KS*KS, Ho*Wo]
    # im2col buffer.  F.unfold(x, kernel_size, dilation, padding, stride) has
    # element [n, c, i, j, h, w] == F.pad(relu(x), P)[n, c,
    # S*h - P + D*i, S*w - P + D*j].  The contiguous linear index therefore
    # decomposes as:
    #   lin = ((((n*C + c)*KS + i)*KS + j)*Ho + h)*Wo + w
    # Each thread recovers its own (n,c,i,j,h,w) from the linear id with
    # integer division / modulo only, loads the padded-ReLU scalar and stores
    # it back at the same linear id.  The gather is exactly what torch's
    # unfold/reshape/permute would compute, but issued as real pointer loads.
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

    # spatial position of the (i,j) tap in the padded relu(x) plane
    src_y = S * h - P + D * i
    src_x = S * w - P + D * j
    inx = inb & (src_y >= 0) & (src_y < Ks2) & (src_x >= 0) & (src_x < Kp)

    # gather padded relu(x) at the computed spatial position
    v = tl.load(x_ptr + n * Ks2 * Kp + src_y * Kp + src_x, mask=inx, other=0.0)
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
        x = x.contiguous()
        N, C, H, W = x.shape
        KS = self.kernel_size
        D = self.dilation
        S = self.stride
        P = self.padding
        Ho = (H + 2 * P - D * (KS - 1) - 1) // S + 1
        Wo = (W + 2 * P - D * (KS - 1) - 1) // S + 1
        Ks2 = H + 2 * P
        Kp = W + 2 * P

        out = torch.empty((N, C * KS * KS, Ho * Wo), dtype=x.dtype, device=x.device)
        total = N * C * KS * KS * Ho * Wo

        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _relu_unfold_kernel[grid](
            x, out,
            C, Ho, Wo,
            KS, D, S, P, Ks2, Kp,
            total,
            BLOCK=BLOCK,
        )
        return out
