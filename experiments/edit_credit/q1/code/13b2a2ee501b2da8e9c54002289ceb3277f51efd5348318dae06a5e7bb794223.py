import torch
import triton
import triton.language as tl


@triton.jit
def _addcmul_std_kernel(X, OUT, R, HW, TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    r = tl.arange(0, TILE)
    for base in range(pid, HW, nprogs):
        # base == b*HW + hw  (block of R consecutive elements = one channel axis)
        x = tl.load(X + base + r, mask=r < R, other=0.0).to(tl.float32)
        mean = tl.sum(x) / R.to(tl.float32)
        d = x - mean
        var = tl.sum(d * d) / (R - 1).to(tl.float32)
        std = tl.sqrt(var)
        tl.store(OUT + base + r, std + std * x, mask=r < R)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        TILE = triton.next_power_of_2(C)
        _addcmul_std_kernel[(256,)](x, out, C, HW, TILE=TILE)
        return out
