import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    X, W, BIAS, OUT,
    B_size, C_out, L, L_out,
    C_in: tl.constexpr, K: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    """Compute conv1d: out[b, oc, t] = bias[oc] + sum_{ic,k} x[b,ic,t+k]*w[oc,ic,k]"""
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)

    for l_start in tl.range(0, L_out, BLOCK_L):
        l_off = tl.arange(0, BLOCK_L)
        l_pos = l_start + l_off
        l_mask = l_pos < L_out

        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)

        for ic in tl.range(0, C_in):
            x_base = X + (pid_b * C_in + ic) * L
            w_base = W + (pid_oc * C_in + ic) * K
            for k in tl.range(0, K):
                x_vals = tl.load(x_base + l_pos + k, mask=l_mask, other=0.0)
                w_val = tl.load(w_base + k)
                acc += x_vals * w_val

        b_val = tl.load(BIAS + pid_oc)
        acc += b_val

        out_ptrs = OUT + (pid_b * C_out + pid_oc) * L_out + l_pos
        tl.store(out_ptrs, acc, mask=l_mask)


@triton.jit
def _ge_zero_kernel(
    IN, OUT,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """out[i] = in[i] >= 0.0, stored as uint8 in a bool tensor"""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    vals = tl.load(IN + offs, mask=mask, other=0.0)
    result = (vals >= 0.0).to(tl.uint8)
    tl.store(OUT + offs, result, mask=mask)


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
        B_size, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1

        # Step 1: compute conv1d into float32 buffer
        conv_out = torch.empty((B_size, C_out, L_out), device=x.device, dtype=torch.float32)

        BLOCK_L = 64
        grid1 = (B_size, C_out)
        _conv1d_kernel[grid1](
            x, self.conv1d_weights, self.conv1d_bias, conv_out,
            B_size, C_out, L, L_out,
            C_in=C_in, K=K,
            BLOCK_L=BLOCK_L,
        )

        # Step 2: ge comparison into bool tensor
        out = torch.empty((B_size, C_out, L_out), device=x.device, dtype=torch.bool)
        total = B_size * C_out * L_out
        BLOCK_SIZE = 1024
        grid2 = (triton.cdiv(total, BLOCK_SIZE),)
        _ge_zero_kernel[grid2](
            conv_out, out,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
