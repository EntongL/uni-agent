import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _xent_kernel(LOGITS, TARGET, OUT, C, HW, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    cb = tl.program_id(1)
    base = cb * BLOCK
    offs_c = base + tl.arange(0, BLOCK)
    c_mask = offs_c < C

    total = 0.0
    for start in range(0, HW, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < HW
        b = offs // HW
        within = offs % HW
        addr = b * C * HW + offs_c[:, None] * HW + within[None, :]
        lm = c_mask[:, None] & m[None, :]
        x = tl.load(LOGITS + addr, mask=lm, other=0.0)
        t = tl.load(TARGET + offs, mask=m, other=0).to(tl.int64)
        mx = tl.max(x, axis=0)
        se = tl.exp(x - mx)
        lse = mx + tl.log(tl.sum(se, axis=0))
        tgt = tl.sum(tl.where(offs_c[:, None] == t[None, :], x, 0.0), axis=0)
        loss = lse - tgt
        total += tl.sum(tl.where(m, loss, 0.0))
        tl.store(OUT + offs, total, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        N = B * C * HW
        gelu_x = torch.empty_like(x)
        gelu_block = 1024
        _gelu_kernel[(triton.cdiv(N, gelu_block),)](x, gelu_x, N, BLOCK=gelu_block)

        total = B * HW
        loss = torch.zeros(1, dtype=x.dtype, device=x.device)
        block = 32
        grid = (triton.cdiv(total, block), triton.cdiv(C, block))
        _xent_kernel[grid](gelu_x, target, loss, C, HW, BLOCK=block)
        return loss[0]
