import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, OUT, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask)
    # tanh-approximation GELU
    inner = x + 0.044715 * x * x * x
    tanh_val = 2.0 / (1.0 + tl.exp(-2.0 * 0.7978845608 * inner)) - 1.0
    y = 0.5 * x * (1.0 + tanh_val)
    tl.store(OUT + offs, y, mask=mask)


@triton.jit
def _ce_kernel(G, T, LOSS, total, n, num_classes, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(G + offs, mask=mask, other=float('-inf'))
    t = tl.load(T + offs, mask=mask, other=0)
    m = tl.max(g, axis=0)
    e = tl.exp(g - m)
    s = tl.sum(e, axis=0)
    loss = -tl.log(e / s)
    tl.store(LOSS + offs, loss, mask=mask)
    tl.atomic_add(LOSS + total, loss, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        dev = x.device
        b, c, h, w = x.shape
        n = b * h * w
        total_elems = n * c

        g = torch.empty((c, n), device=dev, dtype=x.dtype)
        BLOCK = 1024
        _gelu_kernel[(triton.cdiv(total_elems, BLOCK),)](
            x, g, total_elems, BLOCK=BLOCK, num_warps=4)

        g_flat = g.reshape(c, n)
        target_flat = target.reshape(n)

        LOSS = torch.zeros(1, device=dev, dtype=torch.float32)
        total_idx = n  # scalar accumulator slot at offset n
        LOSS2 = torch.empty(n + 1, device=dev, dtype=torch.float32)
        LOSS2[:n].zero_()
        LOSS2[n].zero_()

        _ce_kernel[(triton.cdiv(n, BLOCK),)](
            g_flat, target_flat, LOSS2, n, n, c, BLOCK=BLOCK, num_warps=4)

        total = LOSS2[n]
        return total / n
