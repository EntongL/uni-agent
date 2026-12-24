import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    N, C, K, L,
    BLOCK_L: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one (n, k) and tiles over L.
    n = tl.program_id(0)
    k = tl.program_id(1)

    for l0 in range(0, L, BLOCK_L):
        l_off = l0 + tl.arange(0, BLOCK_L)
        l_mask = l_off < L

        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_off = c0 + tl.arange(0, BLOCK_C)
            for t in range(0, K):
                # input position for kernel tap t: l + (t - (K-1))  (padding mode)
                x_pos = l_off + (t - (K - 1))
                x_mask = l_mask & (x_pos >= 0) & (x_pos < L)
                x = tl.load(x_ptr + (n * C + c_off) * L + x_pos,
                            mask=x_mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + (k * C + c_off) * K + t).to(tl.float32)
                acc += tl.sum(x * w[None, :], axis=0)

        bias = tl.load(bias_ptr + k)
        b = tl.load(b_ptr + k)
        res = acc + bias + b
        tl.store(out_ptr + (n * K + k) * L + l_off,
                 res.to(out_ptr.dtype.element_ty), mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, L = x.shape
        K = self.out_channels
        out = torch.empty((N, K, L), device=x.device, dtype=x.dtype)
        weight = self.conv.weight
        bias = self.conv.bias
        BLOCK_L = 64
        BLOCK_K = 32
        BLOCK_C = 16
        grid = (N, K)
        _conv1d_kernel[grid](
            x, weight, bias, self.bias, out,
            N, C, self.kernel_size, L,
            BLOCK_L=BLOCK_L, BLOCK_K=BLOCK_K, BLOCK_C=BLOCK_C,
        )
        return out
