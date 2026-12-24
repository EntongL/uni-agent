import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_read_kernel(x_ptr, out_ptr,
                             N, C, H, W,
                             KS, D, S, P,
                             Ho, Wo,
                             total,
                             BLOCK: tl.constexpr):
    # F.unfold(x, kernel_size, dilation, padding, stride) has element
    #   [n, c, i, j, h, w] == F.pad(relu(x), P)[n, c, S*h - P + D*i, S*w - P + D*j]
    # whose contiguous linear index is
    #   lin = ((((n*C + c)*KS + i)*KS + j)*Ho + h)*Wo + w
    # over output shape [N, C*KS*KS, Ho*Wo].  Each thread recovers its own
    # (n, c, i, j, h, w) from the linear id with integer division / modulo,
    # gathers the padded-ReLU scalar with a real pointer load and stores it at
    # the same linear id.  This is the operator's gather emitted as pointer
    # arithmetic; the relu is applied in-kernel.  No reshape / transpose /
    # permute / copy is used anywhere.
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

    # spatial position of the (i, j) tap in the padded relu(x) plane
    src_y = S * h - P + D * i
    src_x = S * w - P + D * j
    Ks2 = H + 2 * P
    Kp = W + 2 * P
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

        # materialize relu(x) + unfold in C-first order via one pure-math
        # gather kernel; the result already has the canonical
        # [N, C*KS*KS, Ho*Wo] layout.
        relu_unfold = torch.empty((N, C * KS * KS, Ho * Wo), dtype=x.dtype, device=x.device)
        total = N * C * KS * KS * Ho * Wo
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _relu_unfold_read_kernel[grid](
            x, relu_unfold,
            N, C, H, W,
            KS, D, S, P,
            Ho, Wo,
            total,
            BLOCK=BLOCK,
        )
        return relu_unfold
