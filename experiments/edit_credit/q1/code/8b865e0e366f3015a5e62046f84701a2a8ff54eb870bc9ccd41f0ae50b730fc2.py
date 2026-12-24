import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sse_kernel(PRED, TGT, PART, total, NPROG, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(pid, total, NPROG):
        offs = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        p = tl.load(PRED + offs, mask=mask)
        t = tl.load(TGT + offs, mask=mask)
        diff = tl.sub(p, t)
        sq = tl.mul(diff, diff)
        acc += sq
    sse = tl.sum(acc, axis=0)
    tl.store(PART + pid, sse)


@triton.jit
def _finalize_kernel(PART, OUT, NPROG, total):
    offs = tl.arange(0, 256)
    mask = offs < NPROG
    s = tl.load(PART + offs, mask=mask, other=0.0)
    sse = tl.sum(s, axis=0)
    mean = sse / total
    tl.store(OUT, mean)


@triton.jit
def _logical_not_kernel(X, OUT):
    v = tl.load(X)
    tl.store(OUT, (v < 1))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        total = pred.numel()
        device = pred.device

        BLOCK_SIZE = 1024
        NPROG = 256

        part = torch.empty(NPROG, dtype=torch.float32, device=device)
        _sse_kernel[(NPROG,)](pred, tgt, part, total, NPROG, BLOCK_SIZE=BLOCK_SIZE)

        loss_f32 = torch.empty((), dtype=torch.float32, device=device)
        _finalize_kernel[(1,)](part, loss_f32, NPROG, total)

        result = torch.empty((), dtype=torch.bool, device=device)
        _logical_not_kernel[(1,)](loss_f32, result)
        return result
