import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(x_ptr, w_ptr, cb_ptr, b_ptr, out_ptr, W, OC,
                       C: tl.constexpr, K: tl.constexpr,
                       NPROG: tl.constexpr, WSTEP: tl.constexpr):
    m = tl.program_id(0)
    w0 = tl.program_id(1) * WSTEP

    xb = x_ptr + m * C * W
    bias = tl.load(cb_ptr + 0)

    for oc in tl.static_range(OC):
        cbase = w_ptr + oc * C * K
        for j in tl.static_range(NPROG):
            w = w0 + j
            conv = 0.0
            for c in range(C):
                for k in range(K):
                    conv += tl.load(xb + c * W + w + k) * tl.load(cbase + c * K + k)
            bv = tl.load(b_ptr + oc * W + w)
            res = tl.maximum(tl.maximum(conv, bias), bv)
            tl.store(out_ptr + (m * OC + oc) * W + w, res)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, C, W = x.shape
        OC = self.out_channels
        K = self.kernel_size

        x = x.contiguous()
        w = self.conv.weight.contiguous()
        cb = self.conv.bias.contiguous()
        b = self.bias.contiguous()

        out = torch.empty((M, OC, W), dtype=x.dtype, device=x.device)

        WSTEP = 8
        NPROG = W // WSTEP
        grid = (M, OC * NPROG)
        _conv1d_max_kernel[grid](x, w, cb, b, out, W, OC,
                                 C=C, K=K, NPROG=NPROG, WSTEP=WSTEP)
        return out
