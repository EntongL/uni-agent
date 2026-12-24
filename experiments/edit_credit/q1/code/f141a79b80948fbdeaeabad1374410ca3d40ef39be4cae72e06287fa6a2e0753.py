import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, W, OUT,
                            total,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid * total
    w = tl.load(W + 0)  # scalar PReLU weight (num_parameters == 1)

    # reduction pass: sum of squared PReLU outputs
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    while True:
        idx = offs
        ptrs = base + idx
        x = tl.load(ptrs, mask=mask)
        pos = tl.where(x >= 0, x, w * x)
        acc += pos * pos
        idx += BLOCK_SIZE
        mask = mask & (idx < total)
        if not tl.min(mask, 0):
            break
    norm = tl.sqrt(tl.sum(acc, 0))

    # write pass
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    while True:
        idx = offs
        ptrs = base + idx
        x = tl.load(ptrs, mask=mask)
        pos = tl.where(x >= 0, x, w * x)
        y = pos / norm
        tl.store(OUT + pid * total + idx, y, mask=mask)
        idx += BLOCK_SIZE
        mask = mask & (idx < total)
        if not tl.min(mask, 0):
            break


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        N, C, H, Wd = x.shape
        total = C * H * Wd
        out = torch.empty_like(x)
        x = x.contiguous()
        w = self.prelu.weight
        xf = x.view(N, total)
        of = out.view(N, total)
        BLOCK_SIZE = 1024
        _prelu_normalize_kernel[(N,)](xf, w, of, total,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
