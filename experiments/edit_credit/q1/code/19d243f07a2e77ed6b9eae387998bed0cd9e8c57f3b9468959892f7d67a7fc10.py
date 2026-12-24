import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_kernel(
    X, W, BIAS, OUT,
    C_in, C_out, K, L, L_out,
    BLOCK_L: tl.constexpr,
):
    """Single fused kernel: conv1d followed by (>= 0.0) boolean threshold.

    out[b, oc, t] = (bias[oc] + sum_{ic,k} x[b,ic,t+k]*w[oc,ic,k]) >= 0.0

    Grid is (B_size, C_out); each program owns one (batch, out-channel) slice
    and tiles over the output length. All work for a given output element
    (the conv dot-product and the threshold) happens inside this one launch.
    """
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)

    for l_start in tl.range(0, L_out, BLOCK_L):
        l_off = tl.arange(0, BLOCK_L)
        l_pos = l_start + l_off
        l_mask = l_pos < L_out

        # Accumulate the conv1d dot product in float32, mirroring the
        # ic-outer / k-inner reduction order of a direct conv1d GEMM.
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

        # Threshold to boolean in-register, store straight to the bool tensor.
        result = (acc >= 0.0).to(tl.uint8)
        out_ptrs = OUT + (pid_b * C_out + pid_oc) * L_out + l_pos
        tl.store(out_ptrs, result, mask=l_mask)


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

        out = torch.empty((B_size, C_out, L_out), device=x.device, dtype=torch.bool)

        BLOCK_L = 64
        grid = (B_size, C_out)
        _conv1d_ge_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            C_in, C_out, K, L, L_out,
            BLOCK_L=BLOCK_L,
        )

        return out
