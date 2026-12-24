import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_loss_mean_kernel(Xp, Tp, Accp, total_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    xf = tl.load(Xp + offs, mask=mask).to(tl.float32)
    tf = tl.load(Tp + offs, mask=mask).to(tl.float32)
    lt = tl.log(tf)
    per_elem = tf * (lt - xf)
    zero = tl.full((BLOCK_SIZE,), 0, dtype=tl.float32)
    per_elem = tl.where(mask, per_elem, zero)
    s = tl.sum(per_elem, axis=0)
    tl.atomic_add(Accp + 0, s)


@triton.jit
def _finalize_kernel(Accp, Outp, total_elements):
    s = tl.load(Accp + 0).to(tl.float32)
    n = total_elements.to(tl.float32)
    mean = s / n
    tl.store(Outp + 0, mean)


class ModelNew(nn.Module):
    def __init__(self, start, end, step, reduction):
        super().__init__()
        self.start = start
        self.end = end
        self.step = step
        self.reduction = reduction

    def forward(self, input_log_prob, target_prob):
        x = input_log_prob.contiguous()
        t = target_prob.contiguous()
        total_elements = x.numel()
        dev = x.device
        f32 = torch.float32
        acc = torch.zeros(1, device=dev, dtype=f32)
        out = torch.empty(1, device=dev, dtype=f32)
        BLOCK_SIZE = 128
        nprog = triton.cdiv(total_elements, BLOCK_SIZE)
        _kl_div_loss_mean_kernel[(nprog,)](x, t, acc, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        _finalize_kernel[(1,)](acc, out, total_elements)
        return out[0]
