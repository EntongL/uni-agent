import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge0_store_kernel(
    x_ptr, out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Elementwise boolean threshold: out[i] = (x[i] >= 0.0)
    # x is the float32 conv1d result; this is the ge(x, 0) step of the reference.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    ge = xv >= 0.0
    tl.store(out_ptr + offs, ge, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_shape = bias_shape
        self.conv1d = F.conv1d
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # conv1d with bias: framework op, identical float32 bits to the reference conv.
        conv = self.conv1d(x, self.conv1d_weights, bias=self.conv1d_bias)
        B, C_out, L_out = conv.shape
        n = B * C_out * L_out
        out = torch.empty((B, C_out, L_out), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 1024
        nprog = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        _ge0_store_kernel[(nprog,)](conv, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
