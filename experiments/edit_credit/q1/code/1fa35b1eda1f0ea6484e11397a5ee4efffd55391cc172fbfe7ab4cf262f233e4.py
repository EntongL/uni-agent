import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_kernel(
    X, OUT,
    N, C, L,  # input dims: N, C, L (L is the length dim)
    L_out,    # output length = L // stride
    KERNEL_SIZE: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    # Each program handles BLOCK_SIZE output positions along L for one (n, c)
    l_offsets = pid_l * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # For each output position l_out, we average over KERNEL_SIZE input positions
    # input positions: l_out * STRIDE + arange(0, KERNEL_SIZE)
    # We load a 2D block: [BLOCK_SIZE, KERNEL_SIZE]
    base = X + (pid_n * C + pid_c) * L

    # Create 2D index: [BLOCK_SIZE, KERNEL_SIZE]
    # For output index i (0..BLOCK_SIZE-1), input indices are:
    #   (pid_l * BLOCK_SIZE + i) * STRIDE + k for k in 0..KERNEL_SIZE-1
    out_idx = l_offsets  # [BLOCK_SIZE]
    k_idx = tl.arange(0, KERNEL_SIZE)  # [KERNEL_SIZE]

    # 2D offsets: [BLOCK_SIZE, KERNEL_SIZE]
    # out_idx[:, None] * STRIDE + k_idx[None, :]
    in_2d = out_idx[:, None] * STRIDE + k_idx[None, :]

    mask_2d = (out_idx[:, None] < L_out) & (in_2d[None, :] < L)

    vals = tl.load(base + in_2d, mask=mask_2d, other=0.0)

    # Average over kernel dimension
    avg = tl.sum(vals, axis=1) / KERNEL_SIZE  # [BLOCK_SIZE]

    # GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Using tanh approximation for numerical stability
    # Standard GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt_2_over_pi = 0.7978845608028654
    # tanh approximation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # But let's use the erf-based one which matches nn.GELU exactly
    # nn.GELU() uses 'none' approximation which is exact erf
    # 0.5 * x * (1 + erf(x / sqrt(2)))
    # tl.erf is available in triton
    x_gelu = avg
    erf_arg = x_gelu * 0.7071067811865476  # 1/sqrt(2)
    gelu_out = 0.5 * x_gelu * (1.0 + tl.erf(erf_arg))

    out_mask = out_idx < L_out
    out_ptr = OUT + (pid_n * C + pid_c) * L_out + out_idx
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
