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
    # gelu (erf)
    y = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _xent_kernel(LOGITS, TARGET, OUT, C, H, W, BLOCK: tl.constexpr):
    # grid over (H*W, num_c_blocks); each program handles BLOCK pixels and
    # one contiguous block of classes.
    p = tl.program_id(0)
    cb = tl.program_id(1)
    base = cb * BLOCK
    offs_c = base + tl.arange(0, BLOCK)
    c_mask = offs_c < C

    total = 0.0
    for start in range(0, H * W, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < H * W
        # logit layout: (B, C, H, W) contiguous; pixel p in (B,H,W) at
        # b*HW + h*w + w, class c -> b*C*HW + c*HW + pixel
        idx = offs  # pixel index
        b = idx // (H * W)
        within = idx % (H * W)
        addr = b * C * H * W + offs_c[:, None] * H * W + within[None, :]
        lm = c_mask[:, None] & m[None, :]
        x = tl.load(LOGITS + addr, mask=lm, other=0.0)
        t = tl.load(TARGET + idx, mask=m, other=0).to(tl.int64)
        # per-pixel: logsumexp over classes
        mx = tl.max(x, axis=0)
        se = tl.exp(x - mx)
        lse = mx + tl.log(tl.sum(se, axis=0))
        # logit of target class
        tgt = tl.sum(tl.where(offs_c[:, None] == t[None, :], x, 0.0), axis=0)
        loss = lse - tgt
        total += tl.sum(tl.where(m, loss, 0.0))
        tl.store(OUT + idx, total, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        x = x.contiguous()
        B, C, H, W = x.shape
        N = B * C * H * W
        gelu_x = torch.empty_like(x)
        gelu_block = 1024
        _gelu_kernel[(triton.cdiv(N, gelu_block),)](x, gelu_x, N, BLOCK=gelu_block)

        total = B * H * W
        loss = torch.zeros(1, dtype=x.dtype, device=x.device)
        block = 128
        grid = (triton.cdiv(total, block), triton.cdiv(C, block))
        _xent_kernel[grid](gelu_x, target, loss, C, H, W, BLOCK=block)
        return loss[0]
