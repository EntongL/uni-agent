import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_reduce_kernel(pred_ptr, tgt_ptr, loss_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    stride = num_programs * BLOCK_SIZE

    acc = tl.zeros((), dtype=tl.float32)
    start = pid * BLOCK_SIZE
    end = tl.minimum(start + stride, numel)
    for off in range(start, end, BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        a = tl.load(pred_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(tgt_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        diff = a - b
        acc += tl.sum(diff * diff, axis=0)
    tl.atomic_add(loss_ptr, acc)


@triton.jit
def _logical_not_kernel(loss_ptr, out_ptr, numel):
    s = tl.load(loss_ptr)
    loss = s / numel
    out = (loss == 0.0).to(tl.int8)
    tl.store(out_ptr, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        predictions = predictions.contiguous()
        targets = targets.contiguous()
        numel = predictions.numel()
        device = predictions.device

        loss = torch.zeros((), dtype=torch.float32, device=device)
        out = torch.empty((), dtype=torch.int8, device=device)

        BLOCK_SIZE = 1024
        _mse_reduce_kernel[(256,)](
            predictions, targets, loss, numel, BLOCK_SIZE=BLOCK_SIZE
        )
        _logical_not_kernel[(1,)](loss, out, numel)

        return out
