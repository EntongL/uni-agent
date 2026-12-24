import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_kernel(X, Y, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    eq = (x == y).to(tl.float32)
    clamped = tl.minimum(tl.maximum(eq, 0.0), 1.0)
    tl.store(Out + offsets, clamped, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super(ModelNew, self).__init__()
        self.threshold = threshold

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        nprogs = triton.cdiv(n_elements, BLOCK_SIZE)
        _eq_clamp_kernel[(nprogs,)](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
