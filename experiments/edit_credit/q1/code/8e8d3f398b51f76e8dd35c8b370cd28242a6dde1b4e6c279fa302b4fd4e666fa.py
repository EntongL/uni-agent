import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_loss_not_kernel(pred_ptr, tgt_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    # One program per sample.  For each length-N sample compute the MSELoss
    # mean-of-squared-differences, then store the NOT of its truthiness as an
    # int8:  bit = 0 if the loss is truthy (non-zero), else 1 (loss is 0 /
    # falsy -> logical_not True).  The loss is a mean of squared differences,
    # so it is 0 iff every squared difference in the sample is exactly 0.
    pid = tl.program_id(0)
    base = pid * N
    acc = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        offs = base + start + tl.arange(0, BLOCK_SIZE)
        mask = offs < base + N
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0)
        d = p - t
        acc += tl.sum(d * d, 0)
    loss_nonzero = acc > 0.0
    not_loss = tl.cast(loss_nonzero, tl.int8) ^ 1
    out_ptr_i = out_ptr.to(tl.pointer_type(tl.int8))
    tl.store(out_ptr_i + pid, not_loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        M = predictions.shape[0]
        N = predictions.numel() // M
        pred_flat = predictions.reshape(M, N)
        tgt_flat = targets.reshape(M, N)

        out_byte = torch.empty(M, device=predictions.device, dtype=torch.uint8)
        _mse_loss_not_kernel[(M,)](pred_flat, tgt_flat, out_byte, M, N, BLOCK_SIZE=1024)

        out_bool = out_byte.cpu().to(torch.int64).to(torch.bool)
        return [bool(x) for x in out_bool.tolist()]


def get_inputs():
    predictions = torch.randn(32, 16, 32, 32)
    targets = torch.randn(32, 16, 32, 32)
    return [predictions, targets]


def get_init_inputs():
    return []
