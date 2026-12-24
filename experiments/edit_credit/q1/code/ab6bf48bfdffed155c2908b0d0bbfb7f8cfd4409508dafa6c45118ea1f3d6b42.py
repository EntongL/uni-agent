import torch
import triton
import triton.language as tl


@triton.jit
def _relu_eq_loop(X, Y, Out, total, nblk, BLOCK_SIZE: tl.constexpr):
    start_pid = tl.program_id(0)
    numprog = tl.num_programs(0)
    for blk in tl.range(start_pid, nblk, numprog):
        block_start = blk * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < total
        x = tl.load(X + offsets, mask=mask)
        y = tl.load(Y + offsets, mask=mask)
        rx = tl.maximum(x, 0.0)
        res = (rx == y)
        tl.store(Out + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = out.numel()
        BLOCK_SIZE = 128
        nblk = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        _relu_eq_loop[(256,)](x, y, out, n, nblk, BLOCK_SIZE=BLOCK_SIZE)
        return out
