import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, OUT, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    # tanh-approximation GELU
    inner = x + 0.044715 * x * x * x
    tanh_val = 2.0 / (1.0 + tl.exp(-2.0 * 0.7978845608 * inner)) - 1.0
    y = 0.5 * x * (1.0 + tanh_val)
    tl.store(OUT + offs, y, mask=mask)


@triton.jit
def _ce_kernel(G, T, LOSS, n, num_classes, BLOCK: tl.constexpr):
    # axis 0: spatial tiles (grid_size(0)), axis 1: class k (grid_size(1))
    pid = tl.program_id(0)
    k = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    t = tl.load(T + offs, mask=mask, other=0)
    # G layout (num_classes, n); class k is G + k*n
    g = tl.load(G + k * n + offs, mask=mask, other=float('-inf'))
    e = tl.exp(g)
    # logsumexp over classes for each element
    tl.atomic_add(LOSS + offs, tl.log(e), mask=mask)
    # subtract the target logit: element where t == k holds its own logit
    tgt = tl.where(t == k, g, float('-inf'))
    tl.atomic_add(LOSS + n + offs, tl.log(tgt), mask=mask)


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
        BLOCK = 256
        _gelu_kernel[(triton.cdiv(total_elems, BLOCK),)](
            x, g, total_elems, BLOCK=BLOCK, num_warps=4)

        target_flat = target.reshape(n)
        LOSS2 = torch.zeros(2 * n, device=dev, dtype=torch.float32)

        grid = (triton.cdiv(n, BLOCK), c)
        _ce_kernel[grid](
            g, target_flat, LOSS2, n, c, BLOCK=BLOCK, num_warps=4)

        logsumexp = LOSS2[:n]
        logtarget = LOSS2[n:2 * n]
        total = torch.sum(logsumexp - logtarget)
        return total / n
