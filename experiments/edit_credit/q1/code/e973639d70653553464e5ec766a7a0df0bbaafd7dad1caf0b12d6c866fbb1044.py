import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    best_val = tl.full([1], float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros([1], dtype=tl.int32)
    for start in range(0, n_cols, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_cols
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        block_max = tl.max(vals)
        first_in_block = tl.min(tl.where(vals == block_max, offs, n_cols))
        update = block_max > best_val
        best_val = tl.where(update, block_max, best_val)
        best_idx = tl.where(update, first_in_block, best_idx)
    tl.store(out_ptr + row, best_idx)


class ModelNew(torch.nn.Module):
    def __init__(self, device_type):
        super(ModelNew, self).__init__()
        self.device_type = device_type

    def forward(self, x):
        x_clone = torch.clone(x).to(device=self.device_type)
        shape = x_clone.shape
        n_rows = shape[0]
        n_cols = shape[1]
        out = torch.empty((n_rows,), dtype=torch.int64, device=x_clone.device)
        BLOCK = 256
        grid = (n_rows,)
        _argmax_kernel[grid](x_clone, out, n_cols, BLOCK=BLOCK)
        return out
