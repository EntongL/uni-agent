import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_multiply_kernel(
    x_ptr, indices_ptr, multiplier_ptr, out_ptr,
    B, D, J,
    BLOCK_B: tl.constexpr, BLOCK_J: tl.constexpr,
):
    pid_b = tl.program_id(0)
    b_start = pid_b * BLOCK_B

    offs_b = b_start + tl.arange(0, BLOCK_B)
    offs_j = tl.arange(0, BLOCK_J)

    mask_b = offs_b < B
    mask_j = offs_j < J
    mask_2d = mask_b[:, None] & mask_j[None, :]

    # Load indices: (BLOCK_B, BLOCK_J)
    idx_ptrs = indices_ptr + offs_b[:, None] * J + offs_j[None, :]
    gathered_idx = tl.load(idx_ptrs, mask=mask_2d, other=0)

    # Load multiplier: (BLOCK_J,)
    mult_ptrs = multiplier_ptr + offs_j
    mult = tl.load(mult_ptrs, mask=mask_j, other=0.0)

    # Gather x values: x[b, indices[b, j]]
    # x is (B, D), x[b, d] at x_ptr + b * D + d
    x_ptrs = x_ptr + offs_b[:, None].to(tl.int64) * D + gathered_idx.to(tl.int64)
    x_vals = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # Multiply by multiplier[j]
    result = x_vals * mult[None, :]

    # Store output
    out_ptrs = out_ptr + offs_b[:, None] * J + offs_j[None, :]
    tl.store(out_ptrs, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_indices, multiplier_size):
        super().__init__()
        self.multiplier = nn.Parameter(torch.randn(multiplier_size))
        self._num_indices = num_indices

    def forward(self, x, indices):
        B, D = x.shape
        J = self._num_indices
        out = torch.empty((B, J), device=x.device, dtype=x.dtype)

        BLOCK_B = 128
        BLOCK_J = triton.next_power_of_2(J)
        grid = (triton.cdiv(B, BLOCK_B),)
        _gather_multiply_kernel[grid](
            x, indices, self.multiplier, out,
            B, D, J,
            BLOCK_B=BLOCK_B, BLOCK_J=BLOCK_J,
        )
        return out
