import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out,
                     R, C, L,
                     BL: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)

    l0 = (pid % (L // BL)) * BL
    offs_l = l0 + tl.arange(0, BL)

    for rt in range(0, R, num):
        r = rt + pid // (L // BL)
        base = X + r * C * L + offs_l
        acc = tl.full([BL], float("-inf"), dtype=tl.float32)
        for c in range(0, C):
            vals = tl.load(base + c * L)
            acc = tl.maximum(acc, vals)
        out = tl.log2(acc)
        tl.store(Out + (R - num + rt + pid // (L // BL)) * L + offs_l, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        L = H * W
        R = B * L
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        BL = 64
        NUM = 16384
        _max_log2_kernel[(NUM,)](x, out, R, C, L, BL=BL)
        return out
