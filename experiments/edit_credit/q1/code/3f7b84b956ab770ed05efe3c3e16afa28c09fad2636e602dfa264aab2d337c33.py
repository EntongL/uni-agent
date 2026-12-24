import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(x_ptr, w_ptr, cb_ptr, b_ptr, out_ptr, W, OC,
                       C: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // (OC * W)
    rem = pid % (OC * W)
    oc = rem // W
    w = rem % W

    base_in = x_ptr + m * C * W
    acc = 0.0
    for k in range(K):
        for c in range(C):
            acc += tl.load(x_ptr + m * C * W + c * W + (w + k)) * \
                   tl.load(w_ptr + oc * C * K + c * K + k)

    bias = tl.load(cb_ptr + oc)
    acc = tl.maximum(acc, bias)

    bval = tl.load(b_ptr + oc * W + w)
    res = tl.maximum(acc, bval)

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

        grid = (M * OC * W,)
        _conv1d_max_kernel[grid](x, w, cb, b, out, W, OC, C=C, K=K)
        return out
