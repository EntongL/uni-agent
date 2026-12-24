import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out,
                     R, C, L,
                     BL: tl.constexpr):
    l0 = tl.program_id(0) * BL
    offs_l = l0 + tl.arange(0, BL)

    for rt in range(0, R, tl.num_programs(1)):
        r = rt + tl.program_id(1)
        base = X + r * C * L + offs_l
        acc = tl.full([BL], float("-inf"), dtype=tl.float32)
        for c in range(0, C):
            vals = tl.load(base + c * L)
            acc = tl.maximum(acc, vals)
        out = tl.log2(acc)
        tl.store(Out + (R - tl.num_programs(1) + rt + tl.program_id(1)) * L + offs_l, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        L = H * W
        R = B * L
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        BL = 64
        NLT = L // BL
        NUM = 256
        _max_log2_kernel[(NLT, NUM)](x, out, R, C, L, BL=BL)
        return out
