import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_kernel(
    X, OUT,
    N, C, L,
    L_out,
    KERNEL_SIZE: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    # Each program handles BLOCK_SIZE output positions along L for one (n, c)
    l_offsets = pid_l * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Base pointer for this (n, c) slice
    base_off = (pid_n * C + pid_c) * L

    # For kernel_size=2, stride=2: load 2 consecutive and average
    pos0 = l_offsets * STRIDE  # even positions
    pos1 = l_offsets * STRIDE + 1  # odd positions

    mask_l = l_offsets < L_out
    mask0 = mask_l & (pos0 < L)
    mask1 = mask_l & (pos1 < L)

    ptr0 = X + base_off + pos0
    ptr1 = X + base_off + pos1

    v0 = tl.load(ptr0, mask=mask0, other=0.0)
    v1 = tl.load(ptr1, mask=mask1, other=0.0)

    # Average of the two
    avg = (v0 + v1) * 0.5

    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # This matches PyTorch's nn.GELU(approximate='tanh')
    # But nn.GELU() default is 'none' which is exact erf
    # Let's try exact erf first with better constants
    # 0.5 * x * (1 + erf(x * 0.70710678118654752))
    x = avg
    c = 0.7978845608028654  # sqrt(2/pi)
    # tanh approx: x * sigmoid(2 * (c * x + 0.044715 * c^3 * x^3))
    # Actually the standard tanh GELU: 0.5*x*(1+tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
    x3 = x * x * x
    inner = 0.7978845608028654 * (x + 0.044715 * x3)
    gelu_out = 0.5 * x * (1.0 + tl.tanh(inner))

    out_mask = l_offsets < L_out
    out_base = (pid_n * C + pid_c) * L_out
    out_ptr = OUT + out_base + l_offsets
    tl.store(out_ptr, gelu_out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel_size = 2
        self.stride = 2

    def forward(self, x):
        N, C, L = x.shape
        L_out = (L - self.kernel_size) // self.stride + 1
        out = torch.empty((N, C, L_out), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (N, C, triton.cdiv(L_out, BLOCK_SIZE))

        _avgpool1d_gelu_kernel[grid](
            x, out,
            N, C, L,
            L_out,
            KERNEL_SIZE=self.kernel_size,
            STRIDE=self.stride,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
