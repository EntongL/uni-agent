import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_kernel(x_ptr, target_ptr, out_ptr, batch: tl.constexpr, classes: tl.constexpr):
    # Single program: loop over all rows, accumulate the full KLDivLoss sum.
    # F.kl_div default (log_target=False, reduction='mean'):
    #   elementwise = target * (log(target) - input)
    #   loss = sum / (batch * classes)
    total = tl.zeros([classes], dtype=tl.float32)
    for row in range(batch):
        cols = tl.arange(0, classes)
        x = tl.load(x_ptr + row * classes + cols)
        t = tl.load(target_ptr + row * classes + cols)
        prob = tl.sigmoid(x)
        total += t * (tl.log(t) - prob)
    loss = tl.sum(total) / (batch * classes)
    tl.store(out_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        batch, classes = x.shape
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _kl_div_kernel[(1,)](
            x, target, out, batch, classes,
            num_warps=4,
        )
        return out
