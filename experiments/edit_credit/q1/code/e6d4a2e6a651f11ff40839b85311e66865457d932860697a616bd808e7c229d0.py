import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_flat(Xp, Op,
                      total, CS, C2S, C2, S,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    b = offs // C2S
    rem = offs - b * C2S
    i = rem // S
    s = rem - i * S

    in_base = b * CS + i * S + s
    a = tl.load(Xp + in_base, mask=mask, other=0.0)
    g = tl.load(Xp + in_base + C2 * S, mask=mask, other=0.0)

    out = a * tl.sigmoid(g)
    tl.store(Op + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, C, S = x.shape
        C2 = C // 2
        x = x.contiguous()
        C2S = C2 * S
        CS = C * S
        total = B * C2S
        out = torch.empty((B, C2S), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _glu_flatten_flat[grid](x, out, total, CS, C2S, C2, S, BLOCK_SIZE=BLOCK_SIZE)
        return out
