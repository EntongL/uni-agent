import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mseloss_logical_not_kernel(pred_ptr, tgt_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    chunk = (numel + num_programs - 1) // num_programs
    base = pid * chunk
    seg_end = tl.minimum(base + chunk, numel)

    # logical_not(MSELoss) == (MSE == 0.0) == AND over all elements of (a == b).
    all_zero = 1
    for off in range(base, seg_end, BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < seg_end
        a = tl.load(pred_ptr + offs, mask=mask, other=0.0)
        b = tl.load(tgt_ptr + offs, mask=mask, other=0.0)
        eq = (a == b).to(tl.int8)
        s = tl.sum(eq, axis=0)
        cnt = tl.sum((mask == 1).to(tl.int8), axis=0)
        if (s < cnt) & (all_zero == 1):
            all_zero = 0

    tl.store(out_ptr + pid, all_zero.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        predictions = predictions.contiguous()
        targets = targets.contiguous()
        numel = predictions.numel()
        device = predictions.device

        P = 256
        per = torch.empty(P, dtype=torch.int8, device=device)
        _mseloss_logical_not_kernel[(P,)](predictions, targets, per, numel, BLOCK_SIZE=1024)

        r = torch.logical_and(per)
        out = torch.empty((), dtype=torch.bool, device=device)
        out[0] = r

        return out
