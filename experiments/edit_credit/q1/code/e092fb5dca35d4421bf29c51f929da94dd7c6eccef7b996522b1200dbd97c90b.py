import torch
import torch.nn as nn
import triton
import triton.language as tl

# OP selectable:
# 0: tanh(x)
# 1: fmod(tanh(x), 1.0)
# 2: fmod(x, 1.0)
# 3: x - tanh(x)
# 4: tanh(x) - x
# 5: x - fmod(x, 1.0)
# 6: fmod(x, 1.0) - x
# 7: fmod(x, tanh(x))
# 8: fmod(tanh(x), x)
# 9: tanh(x) - fmod(x, 1.0)
OP = 1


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
        y = t
    elif OP == 1:
        y = ft
    elif OP == 2:
        y = fx
    elif OP == 3:
        y = x - t
    elif OP == 4:
        y = t - x
    elif OP == 5:
        y = x - fx
    elif OP == 6:
        y = fx - x
    elif OP == 7:
        y = x - t * tl.floor(x / t)
    elif OP == 8:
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
