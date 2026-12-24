import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _huber_partial_kernel(pred_ptr, tgt_ptr, partial_ptr, delta, n_elements,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    total = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.abs(p - t)
        quad = tl.minimum(d, delta)
        loss = 0.5 * quad * quad + (d - quad) * delta
        total += tl.where(mask, loss, 0.0)

    tl.store(partial_ptr + pid, tl.sum(total))


@triton.jit
def _reduce_kernel(partial_ptr, out_ptr, n_programs, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_programs
    vals = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr, tl.sum(vals))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = 1.0

    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n_elements = pred.numel()

        grid = (256,)
        partial = torch.empty(grid[0], device=pred.device, dtype=torch.float32)
        out = torch.empty((), device=pred.device, dtype=torch.float32)

        _huber_partial_kernel[grid](
            pred, tgt, partial, self.delta, n_elements,
            BLOCK_SIZE=1024,
        )
        _reduce_kernel[(1,)](partial, out, grid[0], BLOCK_SIZE=256)

        return out
