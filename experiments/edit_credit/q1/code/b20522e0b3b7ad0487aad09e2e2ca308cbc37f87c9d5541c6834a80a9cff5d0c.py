import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    x_ptr,          # (B, K) fp source, row-major
    idx_ptr,        # (B, J) integer gather indices along dim 1
    mult_ptr,       # (J,) per-column multiplier
    out_ptr,        # (B, J) output
    K,              # source row stride (== x.shape[1])
    J_dyn,          # dynamic column count == indices.shape[1]
    BLOCK_J: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_j = tl.arange(0, BLOCK_J)
    jmask = offs_j < J_dyn

    # cols[j] = indices[row, j]  (data-dependent, int)
    cols = tl.load(idx_ptr + row * J_dyn + offs_j, mask=jmask, other=0).to(tl.int64)

    # gathered values: x[row, cols[j]]
    vals = tl.load(x_ptr + row * K + cols, mask=jmask, other=0.0)

    # multiplier broadcast per column: mult[j]
    mvals = tl.load(mult_ptr + offs_j, mask=jmask, other=0.0)

    tl.store(out_ptr + row * J_dyn + offs_j, vals * mvals, mask=jmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_indices, multiplier_size):
        super().__init__()
        # Mirror the reference parameter so shape/dtype/param-count line up.
        self.multiplier = nn.Parameter(torch.randn(multiplier_size))

    def forward(self, x, indices):
        B = x.shape[0]
        K = x.shape[1]
        J_dyn = indices.shape[1]

        out = torch.empty((B, J_dyn), dtype=x.dtype, device=x.device)

        # J_dyn >= 1 always; next_power_of_2(>=1) is a valid constexpr block size.
        BLOCK_J = triton.next_power_of_2(J_dyn)
        # one program per output row; gather + fused column multiply
        _gather_mul_kernel[(B,)](
            x, indices, self.multiplier, out,
            K, J_dyn,
            BLOCK_J=BLOCK_J,
        )
        return out
