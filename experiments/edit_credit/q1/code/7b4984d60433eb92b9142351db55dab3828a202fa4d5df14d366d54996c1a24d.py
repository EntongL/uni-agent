import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(X, T1, T2, Out,
                    B, H, W,
                    c0, c1, c2,
                    c1s, c2s,
                    divisor,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c1s = tl.cast(c1s, tl.int32)
    c2s = tl.cast(c2s, tl.int32)
    HW = H * W
    for off in range(pid, B * HW, tl.num_programs(0)):
        b = off // HW
        hw = off % HW
        c_out = 0
        if c0 > 0:
            for i in tl.range(0, c0):
                x = tl.load(X + ((b * c0 + i) * HW + hw)).to(tl.float32)
                tl.store(Out + ((b * (c0 + c1 + c2) + c_out) * HW + hw),
                         x / divisor)
                c_out += 1
        if c1 > 0:
            for i in tl.range(0, c1):
                v = tl.load(T1 + (i * c1s)).to(tl.float32)
                tl.store(Out + ((b * (c0 + c1 + c2) + c_out) * HW + hw), v)
                c_out += 1
        if c2 > 0:
            for i in tl.range(0, c2):
                v = tl.load(T2 + (i * c2s)).to(tl.float32)
                tl.store(Out + ((b * (c0 + c1 + c2) + c_out) * HW + hw), v)
                c_out += 1


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, c0, H, W = x.shape
        t1 = self.tensor1
        t2 = self.tensor2
        c1 = t1.shape[0]
        c2 = t2.shape[0]
        # channel stride (in elements) for broadcasting a (c,1,1) tensor
        c1s = 1 if c1 == 0 else t1.stride(0)
        c2s = 1 if c2 == 0 else t2.stride(0)
        out = torch.empty((B, c0 + c1 + c2, H, W), dtype=x.dtype, device=x.device)
        grid = (256,)
        _div_cat_kernel[grid](x, t1, t2, out,
                              B, H, W,
                              c0, c1, c2,
                              c1s, c2s,
                              self.divisor,
                              BLOCK=64)
        return out
