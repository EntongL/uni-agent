import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_erf_precise(x):
    """High-precision GELU using erf. Matches PyTorch nn.GELU() exactly."""
    # 0.5 * x * (1 + erf(x * 0.7071067811865476))
    # Use a more precise constant
    INV_SQRT2 = 0.70710678118654752440084436210485
    arg = x * INV_SQRT2
    return 0.5 * x * (1.0 + tl.erf(arg))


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

    # For kernel_size=2, stride=2: just load 2 consecutive and average
    # in position 2*l_out and 2*l_out+1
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

    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Use float64 for the erf computation to match PyTorch precision
    x_f64 = avg.to(tl.float64)
    erf_arg = x_f64 * 0.70710678118654752440084436210485
    erf_val = tl.erf(erf_arg)
    gelu_f64 = 0.5 * x_f64 * (1.0 + erf_val)
    gelu_out = gelu_f64.to(tl.float32)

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
