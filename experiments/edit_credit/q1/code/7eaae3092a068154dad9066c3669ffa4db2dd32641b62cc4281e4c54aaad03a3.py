import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(x_ptr, w_ptr, cb_ptr, b_ptr, out_ptr,
                        M, C, W, OC,
                        K: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // OC
    oc = pid % OC

    base_in = x_ptr + m * C * W

    acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
    for k in tl.static_range(K):
        xk = tl.load(base_in + tl.arange(C)[:, None] * W + (k + tl.arange(BLOCK_W))[None, :],
                     mask=(k + tl.arange(BLOCK_W))[None, :] < W, other=0.0)
        wk = tl.load(w_ptr + oc * C * K + tl.arange(C) * K + k)
        acc += tl.sum(xk * wk[:, None], axis=0)

    bias = tl.load(cb_ptr + oc)
    acc = tl.maximum(acc, bias)

    bval = tl.load(b_ptr + oc * W + tl.arange(BLOCK_W))
    res = tl.maximum(acc, bval)

    out_base = out_ptr + (m * OC + oc) * W
    tl.store(out_base + tl.arange(BLOCK_W), res, mask=tl.arange(BLOCK_W) < W)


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

        BLOCK_W = max(16, triton.next_power_of_2(W))
        grid = (M * OC,)
        _conv1d_max_kernel[grid](x, w, cb, b, out, M, C, W, OC, K=K, BLOCK_W=BLOCK_W)
        return out
