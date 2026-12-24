import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _huber_loss_kernel(pred_ptr, tgt_ptr, out_ptr, delta, n_elements,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    step = nprog * BLOCK_SIZE
    start = pid * BLOCK_SIZE
    end = n_elements

    acc = 0.0
    while start < end:
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.abs(p - t)
        quad = tl.minimum(d, delta)
        loss = 0.5 * quad * quad + (d - quad) * delta
        acc += tl.sum(tl.where(mask, loss, 0.0))
        start += step

    tl.atomic_add(out_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = 1.0

    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n_elements = pred.numel()

        out = torch.zeros((), device=pred.device, dtype=torch.float32)

        BLOCK_SIZE = 1024
        grid = (256,)
        _huber_loss_kernel[grid](
            pred, tgt, out, self.delta, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
