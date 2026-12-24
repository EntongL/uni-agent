import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_ge_kernel(
    X, W, B, OUT,
    B_size, C_in, C_out, L, K,
    BLOCK_L: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_l = tl.program_id(2)

    l_offsets = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = l_offsets < L

    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)

    for ic in tl.range(0, C_in):
        for k in tl.range(0, K):
            # x[b, ic, t + k] for t in l_offsets
            x_ptrs = X + (pid_b * C_in + ic) * L + (l_offsets + k)
            x_mask = l_mask & (l_offsets + k < L)
            x_vals = tl.load(x_ptrs, mask=x_mask, other=0.0)
            w_ptrs = W + (pid_oc * C_in + ic) * K + k
            w_val = tl.load(w_ptrs)
            acc += x_vals * w_val

    # add bias
    b_ptr = B + pid_oc
    b_val = tl.load(b_ptr)
    acc += b_val

    # ge: acc >= 0 -> store as uint8 (boolean)
    result = (acc >= 0.0).to(tl.uint8)

    out_ptrs = OUT + (pid_b * C_out + pid_oc) * L + l_offsets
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

        out = torch.empty((B_size, C_out, L), device=x.device, dtype=torch.bool)

        BLOCK_L = 64
        grid = (B_size, C_out, triton.cdiv(L, BLOCK_L))

        _conv1d_relu_ge_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            B_size, C_in, C_out, L, K,
            BLOCK_L=BLOCK_L,
        )

        return out
