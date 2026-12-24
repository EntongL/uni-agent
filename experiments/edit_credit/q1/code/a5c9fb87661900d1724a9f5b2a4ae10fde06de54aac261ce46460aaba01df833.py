import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kl_kernel(x_ptr, target_ptr, out_ptr, num_rows, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < num_rows
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    silu = x * tl.sigmoid(x)
    # KLDivLoss(batchmean): sum(target * (log(target) - silu)) / batch
    # target is a softmax distribution, non-negative.
    loss = tl.sum(t * (tl.log(t + 1e-12) - silu)) / num_rows
    tl.store(out_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        numel = x.numel()
        grid = (1,)
        _silu_kl_kernel[grid](x, target, out, numel, BLOCK=triton.next_power_of_2(numel))
        return out
