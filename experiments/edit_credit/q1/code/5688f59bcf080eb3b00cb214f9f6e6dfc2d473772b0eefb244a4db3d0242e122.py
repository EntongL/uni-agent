import torch
import triton
import triton.language as tl


@triton.jit
def _addcmul_std_kernel(X, OUT, C, HW, B, CW, CHW, TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    total = B * C * HW
    r = tl.arange(0, TILE)
    for base in range(pid, total, nprogs):
        # base == b*CHW + c*HW + hw
        x = tl.load(X + base + r * CW, mask=r < C, other=0.0).to(tl.float32)
        mean = tl.sum(x) / C.to(tl.float32)
        d = x - mean
        var = tl.sum(d * d) / (C - 1).to(tl.float32)
        std = tl.sqrt(var)
        std2 = std * std
        tl.store(OUT + base + r * CW, std2 + x, mask=r < C)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        CW = HW            # stride of channel c within a (b,hw) block
        CHW = C * HW       # stride of batch
        out = torch.empty_like(x)
        TILE = triton.next_power_of_2(C)
        _addcmul_std_kernel[(256,)](x, out, C, HW, B, CW, CHW, TILE=TILE)
        return out
