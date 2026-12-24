import torch
import triton
import triton.language as tl


@triton.jit
def _bce_sum_kernel(logits_ptr, targets_ptr, out_ptr, total, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    z = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    y = tl.load(targets_ptr + offs, mask=mask, other=0.0)
    abs_z = tl.abs(z)
    loss = tl.maximum(z, 0.0) - z * y + tl.log(1.0 + tl.exp(-abs_z))
    s = tl.sum(loss)
    tl.store(out_ptr, s)


class ModelNew(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        total = logits.numel()
        buf = torch.empty(1, device=logits.device, dtype=logits.dtype)
        block = triton.next_power_of_2(total)
        _bce_sum_kernel[(1,)](logits, targets, buf, total, BLOCK=block)
        result = torch.clip(buf[0] / total, 0.0, 1.0)
        return result
