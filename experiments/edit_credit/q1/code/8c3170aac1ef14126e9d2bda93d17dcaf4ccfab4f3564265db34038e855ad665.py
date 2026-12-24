import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_loss_not_kernel(pred_ptr, tgt_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one sample (a length-N 1-D slice) and emits one
    # uint8 bit: the NOT of (that sample's MSELoss < 0).  MSELoss is the mean
    # of squared differences, which is >= 0 for real inputs, so (loss < 0) is
    # False and logical_not(False) is True -> bit 1.  The sign of the summed
    # non-negative squared terms equals the sign of the loss.
    pid = tl.program_id(0)
    base = pid * N
    total = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        offs = base + start + tl.arange(0, BLOCK_SIZE)
        mask = offs < base + N
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0)
        d = p - t
        total += tl.sum(d * d, 0)
    loss_neg = total < 0.0
    out_ptr_i = out_ptr.to(tl.pointer_type(tl.int8))
    tl.store(out_ptr_i + pid, tl.cast(loss_neg, tl.int8) ^ 1)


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

        return [bool(b) for b in out_byte.cpu().tolist()]


def get_inputs():
    predictions = torch.randn(32, 16, 32, 32)
    targets = torch.randn(32, 16, 32, 32)
    return [predictions, targets]


def get_init_inputs():
    return []
