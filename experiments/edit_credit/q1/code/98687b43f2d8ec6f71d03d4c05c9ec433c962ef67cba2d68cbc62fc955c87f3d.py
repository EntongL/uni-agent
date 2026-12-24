import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(X, OUT,
                        N,
                        BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)
    base_offset = row_idx.to(tl.int64) * N
    col_offsets = tl.arange(0, BLOCK_N)
    valid_mask = col_offsets < N
    ptrs = X + base_offset + col_offsets
    loaded_vals = tl.load(ptrs, mask=valid_mask, other=float('-inf'))
    row_max_val = tl.max(loaded_vals, axis=0)
    shifted_exps = tl.exp(loaded_vals - row_max_val)
    # zero out invalid positions in exp
    shifted_exps = tl.where(valid_mask, shifted_exps, 0.0)
    denom_accum = tl.sum(shifted_exps, axis=0)
    reciprocal_denom = 1.0 / denom_accum
    normalized = shifted_exps * reciprocal_denom
    out_ptrs = OUT + base_offset + col_offsets
    tl.store(out_ptrs, normalized, mask=valid_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        detached_in = torch.detach(x)
        dim0_size, dim1_size = detached_in.shape
        flat_in = detached_in.contiguous()
        result_buf = torch.empty((dim0_size, dim1_size), dtype=flat_in.dtype, device=flat_in.device)
        next_p2_width = triton.next_power_of_2(dim1_size)
        _softmax_row_kernel[(dim0_size,)](
            flat_in, result_buf,
            dim1_size,
            BLOCK_N=next_p2_width,
        )
        return result_buf
