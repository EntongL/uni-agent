import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_kernel(PRED, TGT, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(pid, total, nprog):
        offs = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        p = tl.load(PRED + offs, mask=mask)
        t = tl.load(TGT + offs, mask=mask)
        diff = p - t
        sq = diff * diff
        acc += sq
    sse = tl.sum(acc, axis=0)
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

        loss = torch.empty((), dtype=torch.float32, device=device)
        _mse_kernel[(256,)](pred, tgt, loss, total, BLOCK_SIZE=BLOCK_SIZE)

        result = torch.empty((), dtype=torch.bool, device=device)
        _logical_not_kernel[(1,)](loss, result)
        return result
