import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, Out, TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles a chunk of elements, accumulate sum of squares
    # Use a simple approach: one program does all work since 8192 elements is small
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype)
    offset = 0
    while offset < TOTAL:
        idx = offset + tl.arange(0, BLOCK_SIZE)
        mask = idx < TOTAL
        xv = tl.load(X + idx, mask=mask)
        yv = tl.load(Y + idx, mask=mask)
        diff = xv - yv
        acc += diff * diff
        offset += BLOCK_SIZE
    total_sq = tl.sum(acc)
    dist = tl.sqrt(total_sq)
    pi_val = 3.141592653589793
    result = tl.sin(pi_val * dist) / (pi_val * dist)
    tl.store(Out, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        result = torch.empty((), dtype=x.dtype, device=x.device)
        total = x.numel()
        _dist_sinc_kernel[(1,)](x, y, result, total, BLOCK_SIZE=4096)
        return result
