import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_kernel(
    X, W, BIAS, OUT,
    B_size, C_out, L, L_out,
    C_in: tl.constexpr, K: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)

    # Preload all weights for this output channel: shape [C_in, K]
    # We'll load them one (ic,k) at a time in the loop

    for l_start in tl.range(0, L_out, BLOCK_L):
        l_off = tl.arange(0, BLOCK_L)
        l_pos = l_start + l_off
        l_mask = l_pos < L_out

        # Accumulator for BLOCK_L output positions
        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)

        # Loop over input channels
        for ic in tl.range(0, C_in):
            # Load weight row for this (oc, ic): [K] values
            # w[oc, ic, :] is at W + (oc * C_in + ic) * K
            w_base = W + (pid_oc * C_in + ic) * K

            # x[b, ic, :] is at X + (b * C_in + ic) * L
            x_base = X + (pid_b * C_in + ic) * L

            # For k=0: x[b, ic, l_pos + 0]
            x0 = tl.load(x_base + l_pos, mask=l_mask, other=0.0)
            w0 = tl.load(w_base + 0)
            acc += x0 * w0

            # For k=1: x[b, ic, l_pos + 1]
            x1 = tl.load(x_base + l_pos + 1, mask=l_mask, other=0.0)
            w1 = tl.load(w_base + 1)
            acc += x1 * w1

            # For k=2: x[b, ic, l_pos + 2]
            x2 = tl.load(x_base + l_pos + 2, mask=l_mask, other=0.0)
            w2 = tl.load(w_base + 2)
            acc += x2 * w2

        # Add bias
        b_val = tl.load(BIAS + pid_oc)
        acc += b_val

        # Boolean comparison: acc >= 0
        result = (acc >= 0.0).to(tl.uint8)

        out_base = OUT + (pid_b * C_out + pid_oc) * L_out
        tl.store(out_base + l_pos, result, mask=l_mask)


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
            B_size, C_out, L, L_out,
            C_in=C_in, K=K,
            BLOCK_L=BLOCK_L,
        )

        return out
