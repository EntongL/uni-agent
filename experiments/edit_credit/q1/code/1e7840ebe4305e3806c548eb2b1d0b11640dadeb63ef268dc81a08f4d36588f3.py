import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, OUT, C, HW, CW, CHW, BHW, TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    r = tl.arange(0, TILE)
    for base in range(pid, BHW, nprogs):
        # base == b*HW + hw ; the C channel values x[b, 0:C, hw] are C*HW apart
        gather = base + r * CW
        x = tl.load(X + gather, mask=r < C, other=0.0).to(tl.float32)
        mean = tl.sum(x) / C.to(tl.float32)
        d = x - mean
        var = tl.sum(d * d) / (C - 1).to(tl.float32)
        std = tl.sqrt(var)
        std2 = std * std
        # addcmul(std, std, x, value=1) = std^2 + 1.0 * x  (std broadcast over C)
        tl.store(OUT + gather, std2 + x, mask=r < C)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        CW = HW            # stride of the channel axis (dim 1)
        CHW = C * HW       # stride of the batch axis
        BHW = B * HW
        out = torch.empty_like(x)
        TILE = triton.next_power_of_2(C)
        _std_addcmul_kernel[(256,)](x, out, C, HW, CW, CHW, BHW, TILE=TILE)
        return out
