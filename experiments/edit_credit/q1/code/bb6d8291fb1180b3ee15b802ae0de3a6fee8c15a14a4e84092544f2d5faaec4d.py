import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(X, T, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    t = tl.load(T + offs, mask=mask, other=0.0)
    # F.l1_loss(-x, t) = mean(|-x - t|) = mean(|x + t|)
    diff = tl.abs(tl.where(mask, -x - t, 0.0))
    s = tl.sum(diff)
    tl.store(OUT + pid, s)


@triton.jit
def _finalize_kernel(PARTIALS, OUT, nprog, total, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < nprog
    p = tl.load(PARTIALS + offs, mask=mask, other=0.0)
    s = tl.sum(p)
    m = tl.full((), total, tl.float32)
    tl.store(OUT, s / m)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        dtype = x.dtype
        xp = x.view(torch.float32) if dtype == torch.float32 else x.to(torch.float32)
        tp = target.view(torch.float32) if dtype == torch.float32 else target.to(torch.float32)

        total = xp.numel()
        BLOCK = 1024
        nprog = triton.cdiv(total, BLOCK)
        partials = torch.empty(nprog, dtype=torch.float32, device=x.device)
        _neg_l1_kernel[(nprog,)](xp, tp, partials, total, BLOCK_SIZE=BLOCK)

        out_f32 = torch.empty((), dtype=torch.float32, device=x.device)
        FBLK = 1024
        _finalize_kernel[(1,)](partials, out_f32, nprog, total, BLOCK_SIZE=FBLK)

        if dtype == torch.float32:
            return out_f32
        return out_f32.to(dtype)


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]
