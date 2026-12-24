import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(x_ptr, w_ptr, cb_ptr, b_ptr, out_ptr, W, OC,
                       C: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // OC
    oc = pid % OC

    w = tl.arange(W)
    xb = x_ptr + m * C * W
    ob = out_ptr + (m * OC + oc) * W
    bias = tl.load(cb_ptr + oc)
    bv = tl.load(b_ptr + oc * W + w)

    for k in tl.static_range(K):
        wk0 = tl.load(w_ptr + oc * C * K + 0 * K + k)
        wk1 = tl.load(w_ptr + oc * C * K + 1 * K + k)
        wk2 = tl.load(w_ptr + oc * C * K + 2 * K + k)
        x0 = tl.load(xb + 0 * W + w + k)
        x1 = tl.load(xb + 1 * W + w + k)
        x2 = tl.load(xb + 2 * W + w + k)
        conv = x0 * wk0 + x1 * wk1 + x2 * wk2
        res = tl.maximum(tl.maximum(conv, bias), bv)
        tl.store(ob + w, res)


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

        grid = (M * OC,)
        _conv1d_max_kernel[grid](x, w, cb, b, out, W, OC, C=C, K=K)
        return out
