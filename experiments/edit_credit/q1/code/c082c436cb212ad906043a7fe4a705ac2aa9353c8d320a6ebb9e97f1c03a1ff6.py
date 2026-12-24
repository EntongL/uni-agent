import torch
import triton
import triton.language as tl


@triton.jit
def _std_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    mean = total / N
    var = total_sq / N - mean * mean
    std = tl.sqrt(tl.maximum(var, 0.0))
    # result = std_x + std_x * x  (value=1), std_x is scalar per row
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        result = std + std * vals
        tl.store(Out + base + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x is (batch, input_size, height, width); std over dim=1
        batch = shape[0]
        reduction = shape[1]
        spatial = shape[2] * shape[3]
        N = reduction * spatial
        out = torch.empty_like(x)
        _std_kernel[(batch,)](x, out, N, BLOCK=4096)
        return out
