import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_kernel(x_ptr, target_ptr, out_ptr, batch, classes: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, classes)
    x = tl.load(x_ptr + row * classes + cols)
    t = tl.load(target_ptr + row * classes + cols)
    prob = tl.sigmoid(x)
    # KLDivLoss default: log_target * target - prob, reduced over all elements
    val = tl.log(t) * t - prob
    loss = tl.sum(val) / (batch * classes)
    tl.store(out_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        batch, classes = x.shape
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _kl_div_kernel[(batch,)](
            x, target, out, batch, classes,
            num_warps=4,
        )
        return out
