import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(x_ptr, out_ptr, dim_size, total_rows, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for row in range(pid, total_rows, num_progs):
        base = x_ptr + row * dim_size
        best_val = -float('inf')
        best_idx = 0
        for start in range(0, dim_size, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < dim_size
            vals = tl.load(base + offs, mask=mask, other=-float('inf'))
            block_max = tl.max(vals)
            if block_max > best_val:
                best_val = block_max
                eq = (vals == best_val) & mask
                best_idx = tl.min(tl.where(eq, offs, dim_size))
        result = tl.math.tanh(tl.full([1], 0, dtype=tl.float32) + best_idx.to(tl.float32))
        tl.store(out_ptr + row, tl.sum(result))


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
        grid = (256,)
        _argmax_tanh_kernel[(grid,)](
            x_2d, out_2d, dim_size, total_rows,
            BLOCK=BLOCK,
        )
        return out
