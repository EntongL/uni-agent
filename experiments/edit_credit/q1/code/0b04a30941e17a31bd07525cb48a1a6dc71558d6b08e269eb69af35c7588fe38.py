import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_kernel(pred_ptr, tgt_ptr, acc_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    local = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        d = p - t
        local += d * d
    local_sum = tl.sum(local, axis=0)
    tl.atomic_add(acc_ptr, local_sum)
    done = tl.atomic_add(acc_ptr + 1, 1.0)
    if done == (nprog - 1).to(tl.float32):
        total = tl.load(acc_ptr)
        result = total / n_elements
        tl.store(out_ptr, result)
        tl.store(acc_ptr, 0.0)
        tl.store(acc_ptr + 1, 0.0)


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
        state = torch.zeros(2, dtype=torch.float32, device=device)
        output = torch.empty((), dtype=torch.float32, device=device)
        _mse_kernel[(nprog,)](pred, tgt, state, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return output
