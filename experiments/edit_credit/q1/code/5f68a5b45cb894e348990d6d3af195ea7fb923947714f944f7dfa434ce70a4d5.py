import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    x_ptr,          # *fp32 (B, INPUT_DIM)
    idx_ptr,        # *i32  (B, N)   gathered column indices
    mult_ptr,       # *fp32 (N,)
    out_ptr,        # *fp32 (B, N)
    B, INPUT_DIM, N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N

    col_off = n0 + tl.arange(0, BLOCK_N)
    col_mask = col_off < N

    # gather column index for this (row, col)
    gcol = tl.load(idx_ptr + row * N + col_off, mask=col_mask, other=0)

    # x[row, gcol]
    xval = tl.load(x_ptr + row * INPUT_DIM + gcol, mask=col_mask, other=0.0)

    # multiplier[col] broadcast over batch rows
    mval = tl.load(mult_ptr + col_off, mask=col_mask, other=0.0)

    res = xval * mval
    tl.store(out_ptr + row * N + col_off, res, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_indices, multiplier_size):
        super().__init__()
        self.multiplier = nn.Parameter(torch.randn(multiplier_size))
        self._batch_size = input_size[0]
        self._input_dim = input_size[1]
        self._num_indices = num_indices

    def forward(self, x, indices):
        x = x.contiguous()
        idx = indices.contiguous()
        if idx.dtype != torch.int32:
            idx = idx.to(torch.int32)
        B = x.shape[0]
        INPUT_DIM = x.shape[1]
        N = idx.shape[1]

        out = torch.empty((B, N), device=x.device, dtype=x.dtype)

        mult = self.multiplier
        mult = mult.reshape(N).contiguous()

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_N = max(BLOCK_N, 1)
        grid = (B, triton.cdiv(N, BLOCK_N))
        _gather_mul_kernel[grid](
            x, idx, mult, out,
            B, INPUT_DIM, N,
            BLOCK_N=BLOCK_N,
        )
        return out
