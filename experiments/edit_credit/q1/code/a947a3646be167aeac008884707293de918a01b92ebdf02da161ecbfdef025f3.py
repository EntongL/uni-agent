import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kl_kernel(x_ptr, target_ptr, out_ptr, num_classes, BLOCK: tl.constexpr):
    pi = 3.141592653589793
    total = tl.zeros((), dtype=tl.float32)
    for c in range(0, num_classes, BLOCK):
        offs = c + tl.arange(0, BLOCK)
        mask = offs < num_classes
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(target_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        silu = x * tl.sigmoid(x)
        mag = tl.abs(silu).to(tl.float32)
        logv = tl.log(mag).to(tl.float32)
        contrib = tl.where(silu < 0.0, t * (logv + pi), t * logv)
        total += tl.sum(contrib)
    batch_size = tl.num_programs(0)
    tl.store(out_ptr, total / batch_size)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        batch_size, num_classes = x.shape
        out = torch.empty((), dtype=torch.float32, device=x.device)
        _silu_kl_kernel[(batch_size,)](
            x, target, out, num_classes, BLOCK=16, num_warps=1
        )
        return out
