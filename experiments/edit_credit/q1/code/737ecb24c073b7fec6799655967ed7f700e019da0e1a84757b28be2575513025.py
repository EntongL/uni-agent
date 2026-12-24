import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ce_kernel(X, T, OUT, n, num_classes,
               nprog, BLOCK: tl.constexpr):
    # X: [c, n] (NCHW flattened), T: [n] class index per position.
    # Grid is fixed at 256 programs; loop tiles with num_programs.
    for tile in range(tl.program_id(0), nprog, tl.num_programs(0)):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        t = tl.load(T + offs, mask=mask, other=0)
        # per-element max over classes
        m = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
        for k in range(0, num_classes):
            x = tl.load(X + k * n + offs, mask=mask, other=0.0)
            # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
            x = 0.5 * x * (1.0 + tl.erf(x * 0.70710678118654752440))
            m = tl.maximum(m, x)
        # logsumexp = m + log(sum_k exp(g_k - m))
        s = tl.zeros([BLOCK], dtype=tl.float32)
        for k in range(0, num_classes):
            x = tl.load(X + k * n + offs, mask=mask, other=0.0)
            x = 0.5 * x * (1.0 + tl.erf(x * 0.70710678118654752440))
            s += tl.exp(x - m)
        logsumexp = m + tl.log(s)
        # target logit: element-wise gather over class index t
        x_t = tl.load(X + t * n + offs, mask=mask, other=0.0)
        x_t = 0.5 * x_t * (1.0 + tl.erf(x_t * 0.70710678118654752440))
        loss = logsumexp - x_t
        tl.atomic_add(OUT, tl.sum(loss, 0))


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        dev = x.device
        b, c, h, w = x.shape
        n = b * h * w

        x_flat = x.reshape(c, n)
        target_flat = target.reshape(n)
        OUT = torch.zeros(1, device=dev, dtype=torch.float32)
        BLOCK = 256
        nprog = triton.cdiv(n, BLOCK)
        _ce_kernel[(256,)](
            x_flat, target_flat, OUT, n, c,
            nprog, BLOCK=BLOCK, num_warps=4)

        return OUT[0] / n
