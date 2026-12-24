import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * n_cols
    total = tl.zeros([1], dtype=tl.float32)
    max_val = tl.zeros([1], dtype=tl.float32) - float('inf')
    for i in range(0, n_cols, BLOCK):
        cols = i + tl.arange(0, BLOCK)
        vals = tl.load(x_ptr + base + cols)
        max_val = tl.maximum(max_val, tl.max(vals))
    # second pass for sum
    for i in range(0, n_cols, BLOCK):
        cols = i + tl.arange(0, BLOCK)
        vals = tl.load(x_ptr + base + cols)
        total += tl.sum(tl.exp(vals - max_val))
    result = max_val + tl.log(total)
    is_inf = tl.abs(result) == float('inf')
    tl.store(out_ptr + row, is_inf)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=torch.bool, device=x.device)
        _logsumexp_isinf_kernel[(x.shape[0],)](x, out, x.shape[1], BLOCK=256)
        return out
