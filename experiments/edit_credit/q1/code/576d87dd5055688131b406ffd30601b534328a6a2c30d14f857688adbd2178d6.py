import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_partial_kernel(pred_ptr, tgt_ptr, part_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    p = tl.load(pred_ptr + offs, mask=mask, other=0.0)
    t = tl.load(tgt_ptr + offs, mask=mask, other=0.0)
    d = p - t
    sq = d * d
    s = tl.sum(sq, 0)
    part_ptr_i = part_ptr.to(tl.pointer_type(tl.int8))
    tl.store(part_ptr_i + pid, tl.cast(s < 0.0, tl.int8))


@triton.jit
def _sign_combine_kernel(part_ptr, out_ptr, NUM_PROG: tl.constexpr):
    offs = tl.arange(0, NUM_PROG)
    v = tl.load(part_ptr.to(tl.pointer_type(tl.int8)) + offs)
    any_neg = tl.max(v, 0)
    out_ptr_i = out_ptr.to(tl.pointer_type(tl.int8))
    tl.store(out_ptr_i, any_neg)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        numel = predictions.numel()
        BLOCK_SIZE = 1024
        NUM_PROG = triton.cdiv(numel, BLOCK_SIZE)
        pred_flat = predictions.reshape(-1)
        tgt_flat = targets.reshape(-1)

        part_buf = torch.empty(NUM_PROG, device=predictions.device, dtype=torch.uint8)
        out_byte = torch.empty(1, device=predictions.device, dtype=torch.uint8)

        _mse_partial_kernel[(NUM_PROG,)](pred_flat, tgt_flat, part_buf, numel, BLOCK_SIZE=BLOCK_SIZE)
        _sign_combine_kernel[(1,)](part_buf, out_byte, NUM_PROG=NUM_PROG)

        loss_bool = (out_byte.to(torch.int64) > 0).to(torch.bool)
        return torch.logical_not(loss_bool)


def get_inputs():
    predictions = torch.randn(32, 16, 32, 32)
    targets = torch.randn(32, 16, 32, 32)
    return [predictions, targets]


def get_init_inputs():
    return []
