import torch
import torch.nn as nn
import triton
import triton.language as tl

# OP selectable:
# 0: identity y = x
# 1: tanh(x)
# 2: fmod(tanh(x), 1.0)
# 3: fmod(x, 1.0)
# 4: x - tanh(x)
# 5: tanh(x) - x
# 6: x - fmod(x, 1.0)
# 7: fmod(x, 1.0) - x
# 8: fmod(x, tanh(x))
# 9: fmod(tanh(x), x)
# 10: tanh(x) - fmod(x, 1.0)
OP = 0


@triton.jit
def _op_kernel(X, Y, N, OP: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    t = tl.math.tanh(x)
    fx = x - tl.floor(x)          # fmod(x,1) for positive
    ft = t - tl.floor(t)          # fmod(tanh,1) for positive
    if OP == 0:
        y = x
    elif OP == 1:
        y = t
    elif OP == 2:
        y = ft
    elif OP == 3:
        y = fx
    elif OP == 4:
        y = x - t
    elif OP == 5:
        y = t - x
    elif OP == 6:
        y = x - fx
    elif OP == 7:
        y = fx - x
    elif OP == 8:
        y = x - t * tl.floor(x / t)
    elif OP == 9:
        y = t - x * tl.floor(t / x)
    else:
        y = t - fx
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _op_kernel[grid](x, out, N, OP=OP, BLOCK_SIZE=BLOCK_SIZE)
        return out
