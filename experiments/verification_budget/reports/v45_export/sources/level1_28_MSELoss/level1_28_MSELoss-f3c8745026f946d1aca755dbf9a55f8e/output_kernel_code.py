import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mseloss_kernel(pred_ptr, targ_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, n_elements, BLOCK_SIZE * nprog):
        idx = off + pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        p = tl.load(pred_ptr + idx, mask=mask, other=0.0)
        t = tl.load(targ_ptr + idx, mask=mask, other=0.0)
        d = p - t
        acc += d * d
    # reduce within block
    s = tl.sum(acc)
    # atomic accumulate into a running sum buffer
    tl.atomic_add(out_ptr, s)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        p = predictions.contiguous()
        t = targets.contiguous()
        n = p.numel()
        # zero the accumulator
        acc = torch.zeros(1, device=p.device, dtype=torch.float32)
        grid = (256,)
        _mseloss_kernel[grid](p, t, acc, n, BLOCK_SIZE=4096, num_warps=4)
        # mean = sum / n
        result = acc[0] / n
        return result
