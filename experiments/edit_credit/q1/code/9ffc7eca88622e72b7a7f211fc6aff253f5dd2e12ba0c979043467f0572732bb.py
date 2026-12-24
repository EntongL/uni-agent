import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_partial_kernel(PRED, TGT, PART, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    p = tl.load(PRED + offs)
    t = tl.load(TGT + offs)
    d = (p - t) * (p - t)
    tl.store(PART + pid, tl.sum(d))


@triton.jit
def _finalize_kernel(PART, OUT, NPROG, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NPROG
    vals = tl.load(PART + offs, mask=mask, other=0.0)
    s = tl.sum(vals)
    # logical_not of the scalar MSE: MSE is always >= 0, so logical_not is
    # False iff MSE != 0 (i.e. not strictly zero).
    loss_not = s != 0.0
    tl.store(OUT, loss_not.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        preds = predictions.contiguous()
        tgts = targets.contiguous()
        numel = preds.numel()
        BLOCK_SIZE = 1024
        NPROG = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE

        partial = torch.empty(NPROG, device=preds.device, dtype=preds.dtype)
        out = torch.empty((), device=preds.device, dtype=torch.int8)

        _mse_partial_kernel[(NPROG,)](preds, tgts, partial, BLOCK_SIZE=BLOCK_SIZE)
        _finalize_kernel[(1,)](partial, out, NPROG, BLOCK_SIZE=1024)

        # out is a 0-dim int8 tensor; convert to 0-dim bool to match the
        # reference's torch.logical_not(scalar) -> 0-dim bool tensor.
        return out.to(torch.bool)


def get_inputs():
    predictions = torch.randn(32, 16, 32, 32)
    targets = torch.randn(32, 16, 32, 32)
    return [predictions, targets]


def get_init_inputs():
    return []
