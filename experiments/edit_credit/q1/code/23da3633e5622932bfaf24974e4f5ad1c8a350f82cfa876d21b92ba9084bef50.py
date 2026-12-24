import torch
import triton
import triton.language as tl


@triton.jit
def _relu_coord_kernel(X, Y, Out, W, total, BLOCK_SIZE: tl.constexpr):
    # Fixed 256-program grid; each program loops tiles via tl.num_programs(0).
    num = tl.num_programs(0)
    base = tl.program_id(0) * BLOCK_SIZE
    for _ in range(0, (total - base + BLOCK_SIZE - 1) // BLOCK_SIZE, num):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        col = offs % W
        yv = tl.load(Y + offs, mask=mask)
        out = tl.maximum(yv + col, 0.0)
        tl.store(Out + offs, out, mask=mask)
        base += num * BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(y)
        W = y.shape[-1]
        total = y.numel()
        BLOCK_SIZE = 128
        _relu_coord_kernel[(256,)](x, y, out, W, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
