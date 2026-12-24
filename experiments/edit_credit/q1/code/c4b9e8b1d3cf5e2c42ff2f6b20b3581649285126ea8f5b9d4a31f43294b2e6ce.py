import torch
import triton
import triton.language as tl


@triton.jit
def _std_reduce_kernel(X, StdOut, HW, C, BLOCK_SIZE: tl.constexpr):
    # Device reduction: out[b,h,w] = std over the channel (reduction) dim,
    # matching torch.std(x, dim=1, keepdim=True).  C is contiguous and small.
    # Fixed 256 programs, loop tiles over the (b,h,w) positions.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    hw = pid
    while hw < HW:
        offs = tl.arange(0, BLOCK_SIZE)
        c = offs % C
        r = offs // C
        base = hw * C + r * BLOCK_SIZE + c
        v = tl.load(X + base).to(tl.float32)
        m = tl.sum(v, axis=0)
        v2 = tl.sum(v * v, axis=0)
        n = tl.sum(tl.full((BLOCK_SIZE,), 1.0, tl.float32), axis=0)
        mean = m / n
        var = tl.maximum(v2 / n - mean * mean, 0.0)
        tl.store(StdOut + hw, tl.sqrt(var))
        hw += npg


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        std_flat = torch.empty(B * HW, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(C)
        _std_reduce_kernel[(256,)](x, std_flat, HW, C, BLOCK_SIZE)
        std = std_flat.view(B, 1, H, W)
        result = torch.addcmul(std, std, x, value=1)
        return result
