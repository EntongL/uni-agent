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
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    t = tl.load(T + offs, mask=mask, other=0)
    # per-element max over classes
    m = float('-inf')
    for k in range(0, num_classes):
        g = tl.load(G + k * n + offs, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(g, 0))
    # logsumexp = m + log(sum_k exp(g_k - m))
    s = 0.0
    for k in range(0, num_classes):
        g = tl.load(G + k * n + offs, mask=mask, other=float('-inf'))
        s += tl.sum(tl.exp(g - m), 0)
    logsumexp = m + tl.log(s)
    # target logit: element-wise gather over class index t
    g_t = tl.load(G + t * n + offs, mask=mask, other=float('-inf'))
    loss = logsumexp - g_t
    tl.store(LOSS + offs, loss, mask=mask)


@triton.jit
def _reduce_kernel(LOSS, OUT, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(LOSS + offs, mask=mask, other=0.0)
    tl.atomic_add(OUT, tl.sum(x, 0))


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
        LOSS = torch.empty(n, device=dev, dtype=torch.float32)
        _ce_kernel[(triton.cdiv(n, BLOCK),)](
            g, target_flat, LOSS, n, c, BLOCK=BLOCK, num_warps=4)

        OUT = torch.zeros(1, device=dev, dtype=torch.float32)
        _reduce_kernel[(triton.cdiv(n, BLOCK),)](
            LOSS, OUT, n, BLOCK=BLOCK, num_warps=4)

        return OUT[0] / n
