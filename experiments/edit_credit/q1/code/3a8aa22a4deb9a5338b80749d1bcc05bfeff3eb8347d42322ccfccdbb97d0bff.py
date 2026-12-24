import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L,
    K: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)

    offs_t = tl.arange(0, BLOCK_L)

    bias_val = tl.load(b_ptr + pid_oc)

    x_row_base = x_ptr + (pid_b * C_in) * L

    acc = tl.full((BLOCK_L,), 0.0, dtype=x_ptr.dtype.element_ty)

    for k in tl.static_range(K):
        offs_k = k + offs_t
        mask_k = offs_k < L
        for ic in tl.range(0, C_in):
            xv = tl.load(x_row_base + ic * L + offs_k, mask=mask_k, other=0.0)
            wv = tl.load(w_ptr + pid_oc * C_in * K + ic * K + k)
            acc += xv * wv

    out_row_base = out_ptr + (pid_b * C_out + pid_oc) * L
    store_mask = offs_t < L
    res = acc + bias_val
    res = tl.maximum(res, 0.0)
    tl.store(out_row_base + offs_t, res, mask=store_mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_shape = bias_shape
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        out = torch.empty((B, C_out, L), device=x.device, dtype=x.dtype)
        BLOCK_L = _next_pow2(L)
        grid = (B, C_out)
        _conv1d_relu_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            B, C_in, C_out, L,
            K=K,
            BLOCK_L=BLOCK_L,
        )
        return out
