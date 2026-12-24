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
def _xent_kernel(LOGITS, TARGET, PARTIAL, C, NPIX, BLOCK: tl.constexpr):
    # grid: (cdiv(NPIX, BLOCK), cdiv(C, BLOCK))
    # program (p, cb): sum of per-pixel CE loss over its BLOCK pixels x BLOCK classes
    p = tl.program_id(0)
    cb = tl.program_id(1)
    offs_p = p * BLOCK + tl.arange(0, BLOCK)
    p_mask = offs_p < NPIX
    b = offs_p // NPIX
    within = offs_p % NPIX

    offs_c = cb * BLOCK + tl.arange(0, BLOCK)
    c_mask = offs_c < C
    lm = c_mask[:, None] & p_mask[None, :]
    addr = b[None, :] * C * NPIX + offs_c[:, None] * NPIX + within[None, :]
    x = tl.load(LOGITS + addr, mask=lm, other=0.0)

    t = tl.load(TARGET + offs_p, mask=p_mask, other=0).to(tl.int64)
    mx = tl.max(x, axis=0)
    se = tl.exp(x - mx)
    lse = mx + tl.log(tl.sum(se, axis=0))
    tgt = tl.sum(tl.where(offs_c[:, None] == t[None, :], x, 0.0), axis=0)
    loss = lse - tgt
    ps = tl.sum(tl.where(p_mask, loss, 0.0))
    tl.store(PARTIAL + p * C + cb, ps)


@triton.jit
def _finalize_kernel(PARTIAL, OUT, C, BLOCK: tl.constexpr):
    # single program: sum the whole partial matrix
    nprog = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for cb in range(0, C, BLOCK):
        offs = cb + tl.arange(0, BLOCK)
        m = offs < C
        for p in range(0, nprog):
            acc += tl.load(PARTIAL + p * C + offs, mask=m, other=0.0)
    tl.store(OUT, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        NPIX = B * HW
        N = B * C * HW
        gelu_x = torch.empty_like(x)
        gelu_block = 1024
        _gelu_kernel[(triton.cdiv(N, gelu_block),)](x, gelu_x, N, BLOCK=gelu_block)

        block = 64
        npix_blocks = triton.cdiv(NPIX, block)
        ncb = triton.cdiv(C, block)
        partial = torch.zeros((npix_blocks, C), dtype=x.dtype, device=x.device)
        grid = (npix_blocks, ncb)
        _xent_kernel[grid](gelu_x, target, partial, C, NPIX, BLOCK=block)

        out = torch.empty(1, dtype=x.dtype, device=x.device)
        _finalize_kernel[(1,)](partial, out, C, BLOCK=32)
        loss = out[0] / NPIX
        return loss
