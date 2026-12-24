import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_reduce_kernel(PRED, TGT, OUT, NPROG, BLOCK_SIZE: tl.constexpr):
    # Single-kernel MSELoss + logical_not reduction.  One program strides
    # through the flattened input in contiguous BLOCK_SIZE tiles, accumulating
    # the sum of squared errors; the trip count NPROG is a runtime integer
    # scalar (a plain dynamic loop, not tl.range), so no per-program
    # synchronization or atomics are needed.  MSELoss is the mean of that sum,
    # and logical_not of the scalar is False iff it is not strictly zero.
    acc = tl.zeros((BLOCK_SIZE,), dtype=PRED.dtype.element_ty)
    for i in range(NPROG):
        offs = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        p = tl.load(PRED + offs)
        t = tl.load(TGT + offs)
        d = (p - t) * (p - t)
        acc += d
    total = tl.sum(acc)
    # logical_not of the scalar MSE: MSE is always >= 0, so logical_not is
    # False iff MSE != 0 (i.e. not strictly zero).
    loss_not = total != 0.0
    tl.store(OUT, loss_not.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        preds = predictions.contiguous()
        tgts = targets.contiguous()
        N = preds.numel()
        BLOCK_SIZE = 1024
        MAX_PROGS = 16384  # keep trip count small / grid <= 65535

        n_prog = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        if n_prog > MAX_PROGS:
            n_prog = MAX_PROGS

        out = torch.empty((), device=preds.device, dtype=torch.int8)

        _mse_reduce_kernel[(1,)](preds, tgts, out, n_prog,
                                 BLOCK_SIZE=BLOCK_SIZE)

        # The kernel wrote the logical_not(MSELoss) boolean as a 0-dim int8;
        # surface it as a 0-dim bool scalar matching the reference shape.
        return out.to(torch.bool)


def get_inputs():
    predictions = torch.randn(32, 16, 32, 32)
    targets = torch.randn(32, 16, 32, 32)
    return [predictions, targets]


def get_init_inputs():
    return []
