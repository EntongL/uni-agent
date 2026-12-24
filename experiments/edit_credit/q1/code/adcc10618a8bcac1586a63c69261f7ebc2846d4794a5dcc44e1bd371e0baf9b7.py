import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_partial_kernel(pred_ptr, tgt_ptr, part_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        d = p - t
        acc += d * d
    part = tl.sum(acc, axis=0)
    tl.store(part_ptr + pid, part)


@triton.jit
def _mean_kernel(part_ptr, out_ptr, nprog: tl.constexpr, n_elements):
    acc = tl.zeros([nprog], dtype=tl.float32)
    offs = tl.arange(0, nprog)
    mask = offs < nprog
    vals = tl.load(part_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(vals, axis=0)
    result = total / n_elements
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n_elements = pred.numel()
        device = pred.device
        BLOCK_SIZE = 4096
        nprog = 256
        partial = torch.empty(nprog, dtype=torch.float32, device=device)
        _mse_partial_kernel[(nprog,)](pred, tgt, partial, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        output = torch.empty((), dtype=torch.float32, device=device)
        _mean_kernel[(1,)](partial, output, nprog=nprog, n_elements=n_elements)
        return output
