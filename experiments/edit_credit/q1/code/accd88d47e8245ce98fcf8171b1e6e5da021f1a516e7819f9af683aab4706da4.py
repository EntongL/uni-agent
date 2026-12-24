import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kldiv_kernel(X, Target, Out, num_classes, batch_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < num_classes
    x = tl.load(X + pid * num_classes + offs, mask=mask, other=0.0)
    t = tl.load(Target + pid * num_classes + offs, mask=mask, other=0.0)
    silu = x * tl.sigmoid(x)
    # KLDivLoss: loss = sum(target * (log(target) - silu)) / batch_size
    # guard log(0) from masked lanes
    safe_t = tl.where(t > 0, t, 1.0)
    log_t = tl.log(safe_t)
    row = tl.where(mask, t * (log_t - silu), 0.0)
    row_sum = tl.sum(row, axis=0)
    tl.store(Out + pid, row_sum)


@triton.jit
def _mean_kernel(In, Out, batch_size, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, batch_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < batch_size
        v = tl.load(In + offs, mask=mask, other=0.0)
        acc += v
    result = tl.sum(acc, axis=0) / batch_size
    tl.store(Out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        batch_size = x.shape[0]
        num_classes = x.shape[1]
        row_sum = torch.empty(batch_size, dtype=torch.float32, device=x.device)
        out = torch.empty((), dtype=torch.float32, device=x.device)

        BLOCK = triton.next_power_of_2(num_classes)
        _silu_kldiv_kernel[(batch_size,)](
            x, target, row_sum, num_classes, batch_size, BLOCK=BLOCK
        )
        _mean_kernel[(1,)](row_sum, out, batch_size, BLOCK=256)
        return out
