import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_kernel(x_ptr, scratch, out_ptr, N, ratio, DEG2RAD,
                   NUM_BUCKETS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    m = tl.min(x)
    tl.store(scratch + pid, m)
    if pid == 0:
        acc = tl.load(scratch + tl.arange(0, NUM_BUCKETS))
        gmin = tl.min(acc)
        r = gmin * DEG2RAD
        r = r / ratio
        tl.store(out_ptr, r)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        NUM_BUCKETS = 2048
        BLOCK_SIZE = 1024
        while N > NUM_BUCKETS * BLOCK_SIZE:
            BLOCK_SIZE *= 2
        grid = (NUM_BUCKETS,)
        scratch = torch.empty((NUM_BUCKETS,), device=x.device, dtype=x.dtype)
        _reduce_kernel[grid](x, scratch, out, N, float(self.reduction_ratio),
                             DEG2RAD=3.14159265358979323846 / 180.0,
                             NUM_BUCKETS=NUM_BUCKETS, BLOCK_SIZE=BLOCK_SIZE)
        return out
