import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(x_ptr, out_ptr, dim_size, total_rows, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    if row < total_rows:
        base = x_ptr + row * dim_size
        best_val = tl.full([1], float('-inf'), dtype=tl.float32)
        best_idx = tl.full([1], 0, dtype=tl.int32)
        for start in range(0, dim_size, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < dim_size
            vals = tl.load(base + offs, mask=mask, other=float('-inf'))
            is_new = (vals > best_val)
            best_val = tl.maximum(best_val, tl.max(vals))
            eq = (vals == best_val) & mask
            first_in_block = tl.min(tl.where(eq, offs, dim_size))
            best_idx = tl.minimum(best_idx, first_in_block)
        result = tl.math.tanh(best_idx.to(tl.float32))
        tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim_size = shape[1]
        total_rows = shape[0] * shape[2] * shape[3]
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        out_2d = out.reshape(total_rows, dim_size)
        x_2d = x.reshape(total_rows, dim_size)

        BLOCK = 256
        grid = (total_rows,)
        _argmax_tanh_kernel[(grid,)](
            x_2d, out_2d, dim_size, total_rows,
            BLOCK=BLOCK,
        )
        return out
