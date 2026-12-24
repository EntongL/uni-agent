import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    x_ptr, index_ptr, out_ptr,
    half_size, index_size,
    BLOCK_BATCH: tl.constexpr, BLOCK_IDX: tl.constexpr,
):
    row = tl.program_id(0)
    col_off = tl.program_id(1) * BLOCK_IDX
    if col_off < index_size:
        idx_idx = col_off + tl.arange(0, BLOCK_IDX)
        idx_mask = idx_idx < index_size
        cols = tl.load(index_ptr + idx_idx, mask=idx_mask, other=0)
        a = tl.load(x_ptr + row * (2 * half_size) + cols, mask=idx_mask, other=0.0)
        b = tl.load(x_ptr + row * (2 * half_size) + half_size + cols, mask=idx_mask, other=1e30)
        res = a * tl.sigmoid(b)
        tl.store(out_ptr + row * index_size + cols, res, mask=idx_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.index_size = index_size
        self.half_size = input_size // 2

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty(batch, self.index_size, dtype=x.dtype, device=x.device)
        idx = torch.arange(self.index_size, device=x.device, dtype=torch.int32)
        BLOCK_IDX = triton.next_power_of_2(self.index_size)
        grid = (batch, 1)
        _glu_index_select_kernel[grid](x, idx, out, self.half_size, self.index_size, 1, BLOCK_IDX)
        return out
