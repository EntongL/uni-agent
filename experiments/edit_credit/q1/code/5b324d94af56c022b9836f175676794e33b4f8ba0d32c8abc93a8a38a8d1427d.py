import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * n_cols
    max_val = -float('inf')
    for i in range(0, n_cols, BLOCK):
        cols = i + tl.arange(0, BLOCK)
        vals = tl.load(x_ptr + base + cols)
        row_max = tl.max(vals)
        max_val = tl.maximum(max_val, row_max)
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, n_cols, BLOCK):
        cols = i + tl.arange(0, BLOCK)
        vals = tl.load(x_ptr + base + cols)
        total += tl.exp(vals - max_val)
    result = max_val + tl.log(tl.sum(total))
    is_inf = (result == float('inf')) | (result == -float('inf'))
    tl.store(out_ptr + row, is_inf)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=torch.bool, device=x.device)
        _logsumexp_isinf_kernel[(x.shape[0],)](x, out, x.shape[1], BLOCK=256)
        return out
