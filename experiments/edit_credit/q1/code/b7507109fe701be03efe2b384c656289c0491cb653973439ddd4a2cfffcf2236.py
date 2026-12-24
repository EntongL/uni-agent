import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_kernel(pred_ptr, tgt_ptr, sum_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    p = tl.load(pred_ptr + offs, mask=mask)
    t = tl.load(tgt_ptr + offs, mask=mask)
    d = p - t
    sq = d * d
    tl.store(sum_ptr + pid, tl.sum(sq, 0))


@triton.jit
def _reduce_kernel(sum_ptr, loss_ptr, NUM_PROG: tl.constexpr):
    offs = tl.arange(0, NUM_PROG)
    s = tl.load(sum_ptr + offs)
    tl.store(loss_ptr, tl.sum(s, 0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        numel = predictions.numel()
        BLOCK_SIZE = 1024
        NUM_PROG = triton.cdiv(numel, BLOCK_SIZE)
        pred_flat = predictions.reshape(-1)
        tgt_flat = targets.reshape(-1)

        sum_buf = torch.empty(NUM_PROG, device=predictions.device, dtype=torch.float32)
        loss_buf = torch.empty(1, device=predictions.device, dtype=torch.float32)

        _mse_kernel[(NUM_PROG,)](pred_flat, tgt_flat, sum_buf, numel, BLOCK_SIZE=BLOCK_SIZE)
        _reduce_kernel[(1,)](sum_buf, loss_buf, NUM_PROG=NUM_PROG)

        mean = loss_buf / numel
        loss_bool = (mean < 0).to(torch.bool)
        out = torch.logical_not(loss_bool)
        return out


def get_inputs():
    predictions = torch.randn(32, 16, 32, 32)
    targets = torch.randn(32, 16, 32, 32)
    return [predictions, targets]


def get_init_inputs():
    return []
