import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _huber_partial_kernel(pred_ptr, tgt_ptr, part_ptr, delta, n_elements,
                          BLOCK_SIZE: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)
    step = NPROG * BLOCK_SIZE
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

    tl.store(part_ptr + pid, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = 1.0

    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n_elements = pred.numel()

        BLOCK_SIZE = 1024
        NPROG = 256
        part = torch.empty(NPROG, device=pred.device, dtype=torch.float32)

        _huber_partial_kernel[(NPROG,)](
            pred, tgt, part, self.delta, n_elements,
            BLOCK_SIZE=BLOCK_SIZE, NPROG=NPROG,
        )

        return part.sum() / n_elements
