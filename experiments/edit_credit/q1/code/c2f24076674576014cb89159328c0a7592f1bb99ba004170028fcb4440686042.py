import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(X, OUT,
                        B, F2, S, F,
                        FPB, FSP,  # F2*S (out per batch), F*S (in per batch)
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * FPB
    mask = offs < total

    oc = offs % FPB          # out col in [0, F2*S)
    b = offs // FPB
    i = oc // S
    s = oc % S

    a_off = b * FSP + i * S + s
    c_off = b * FSP + (i + F2) * S + s

    a = tl.load(X + a_off, mask=mask)
    c = tl.load(X + c_off, mask=mask)
    res = a * tl.sigmoid(c)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, F, S = x.shape
        F2 = F // 2
        FPB = F2 * S
        FSP = F * S
        out = torch.empty((B, FPB), device=x.device, dtype=x.dtype)
        total = B * FPB
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _glu_flatten_kernel[grid](x, out, B, F2, S, F, FPB, FSP,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
