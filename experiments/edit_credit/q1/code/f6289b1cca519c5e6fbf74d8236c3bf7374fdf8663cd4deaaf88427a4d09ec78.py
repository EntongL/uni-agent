import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(x_ptr, out_ptr, features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * features
    # load the full row in tiles
    acc_max = tl.full([1], float('-inf'), dtype=tl.float32)
    # first pass: find max
    m = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for off in range(0, features, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < features
        vals = tl.load(x_ptr + base + cols, mask=mask, other=float('-inf'))
        m = tl.maximum(m, vals)
    row_max = tl.max(m)
    # second pass: sum exp(x - max)
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, features, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < features
        vals = tl.load(x_ptr + base + cols, mask=mask, other=float('-inf'))
        total += tl.exp(vals - row_max)
    lse = row_max + tl.log(tl.sum(total))
    result = tl.isinf(lse)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, features = x.shape
        out = torch.empty(batch_size, dtype=torch.bool, device=x.device)
        _logsumexp_isinf_kernel[(batch_size,)](x, out, features, BLOCK=1024)
        return out
