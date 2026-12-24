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

    # 2D offsets: [BLOCK_SIZE, KERNEL_SIZE]
    out_idx = l_offsets  # [BLOCK_SIZE]
    k_idx = tl.arange(0, KERNEL_SIZE)  # [KERNEL_SIZE]

    in_2d = out_idx[:, None] * STRIDE + k_idx[None, :]  # [BLOCK_SIZE, KERNEL_SIZE]

    # mask: output index valid AND input index within bounds
    mask_l = l_offsets < L_out  # [BLOCK_SIZE]
    mask_in = in_2d < L  # [BLOCK_SIZE, KERNEL_SIZE]
    mask_2d = mask_l[:, None] & mask_in  # [BLOCK_SIZE, KERNEL_SIZE]

    ptrs_2d = X + base_off + in_2d
    vals = tl.load(ptrs_2d, mask=mask_2d, other=0.0)

    # Average over kernel dimension
    avg = tl.sum(vals, axis=1) / KERNEL_SIZE  # [BLOCK_SIZE]

    # GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    erf_arg = avg * 0.7071067811865476  # 1/sqrt(2)
    gelu_out = 0.5 * avg * (1.0 + tl.erf(erf_arg))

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
