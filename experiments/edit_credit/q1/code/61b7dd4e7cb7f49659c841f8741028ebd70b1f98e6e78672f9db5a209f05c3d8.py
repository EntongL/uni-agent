import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    Xp, Op,
    B, F2, S,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // F2
    f = pid % F2
    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    F = 2 * F2
    base_a = (b * F + f) * S
    base_b = (b * F + (f + F2)) * S
    a = tl.load(Xp + base_a + offs_s, mask=mask_s)
    bb = tl.load(Xp + base_b + offs_s, mask=mask_s)
    res = a * tl.sigmoid(bb)
    out_base = b * (F2 * S) + f * S
    tl.store(Op + out_base + offs_s, res, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, F, S = x.shape
        F2 = F // 2
        out = torch.empty((B, F2 * S), device=x.device, dtype=x.dtype)
        BLOCK_S = triton.next_power_of_2(S)
        grid = (B * F2,)
        _glu_flatten_kernel[grid](x, out, B, F2, S, BLOCK_S=BLOCK_S)
        return out
