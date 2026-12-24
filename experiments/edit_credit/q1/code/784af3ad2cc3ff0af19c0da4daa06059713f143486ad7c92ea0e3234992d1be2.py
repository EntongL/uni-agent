import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kldiv_kernel(X, Target, Out, num_classes, batch_size, BLOCK_C: tl.constexpr, BLOCK_B: tl.constexpr):
    # Single program reduces the whole batch.
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < num_classes
    total = tl.zeros((BLOCK_B,), dtype=tl.float32)
    for b_start in range(0, batch_size, BLOCK_B):
        b_offs = b_start + tl.arange(0, BLOCK_B)
        b_mask = b_offs < batch_size
        idx = b_offs[:, None] * num_classes + c_offs[None, :]
        m = b_mask[:, None] & c_mask[None, :]
        x = tl.load(X + idx, mask=m, other=0.0)
        t = tl.load(Target + idx, mask=m, other=0.0)
        silu = x * tl.sigmoid(x)
        safe_t = tl.where(t > 0, t, 1.0)
        log_t = tl.log(safe_t)
        row = tl.where(m, t * (log_t - silu), 0.0)
        total += tl.sum(row, axis=1)
    result = tl.sum(total, axis=0) / batch_size
    tl.store(Out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        batch_size = x.shape[0]
        num_classes = x.shape[1]
        out = torch.empty((), dtype=torch.float32, device=x.device)

        BLOCK_C = triton.next_power_of_2(num_classes)
        BLOCK_B = 64
        _silu_kldiv_kernel[(1,)](
            x, target, out, num_classes, batch_size,
            BLOCK_C=BLOCK_C, BLOCK_B=BLOCK_B,
            num_warps=4,
        )
        return out
