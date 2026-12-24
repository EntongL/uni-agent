import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_loss_kernel(pred_ptr, tgt_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    # Single reduction program over the whole flattened batch.  Accumulates the
    # MSELoss quantity (sum of squared differences) in fp32; every term is
    # non-negative, so the accumulated sum is exact (never negative).  Emits a
    # uint8 flag: 1 when the loss is truthy (non-zero), 0 when it is exactly 0.
    # For real inputs the loss is non-negative, so its truthiness is exactly
    # (loss > 0).
    acc = tl.zeros((), dtype=tl.float32)
    for start in range(0, numel, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0)
        d = p - t
        acc += tl.sum(d * d, 0)
    loss_nonzero = acc > 0.0
    out_ptr_i = out_ptr.to(tl.pointer_type(tl.int8))
    tl.store(out_ptr_i, tl.cast(loss_nonzero, tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        numel = predictions.numel()
        pred_flat = predictions.reshape(-1)
        tgt_flat = targets.reshape(-1)

        out_byte = torch.empty(1, device=predictions.device, dtype=torch.uint8)
        _mse_loss_kernel[(1,)](pred_flat, tgt_flat, out_byte, numel, BLOCK_SIZE=1024)

        # logical_not(loss) == (loss is falsy) == (loss == 0) == not loss_nonzero.
        loss_nonzero = out_byte.cpu().to(torch.int64).item()
        out = torch.zeros((), dtype=torch.bool)
        if loss_nonzero == 0:
            out = torch.ones((), dtype=torch.bool)
        return out


def get_inputs():
    predictions = torch.randn(32, 16, 32, 32)
    targets = torch.randn(32, 16, 32, 32)
    return [predictions, targets]


def get_init_inputs():
    return []
