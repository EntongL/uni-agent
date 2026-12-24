import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _combined_kernel(x_ptr, target_ptr, out_ptr, loss_ptr, n_x, n_target,
                     BLOCK: tl.constexpr):
    # Each program handles one x-tile for the isin output and accumulates
    # the full (looped) squared-difference sum for the mse loss.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    isin_acc = tl.zeros([BLOCK], dtype=tl.int1)
    mse_acc = tl.zeros([BLOCK], dtype=tl.float32)

    start = 0
    while start < n_x:
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_x
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        t = tl.load(target_ptr + offs, mask=mask, other=0.0)

        d = x.to(tl.float32) - t.to(tl.float32)
        mse_acc += d * d

        # isin for the tile owned by this program
        if start == pid * BLOCK:
            for k in range(n_target):
                tv = tl.load(target_ptr + k)
                isin_acc = isin_acc | (x == tv)

        start += BLOCK

    tl.store(out_ptr + pid * BLOCK + tl.arange(0, BLOCK),
             isin_acc.to(tl.int8),
             mask=(pid * BLOCK + tl.arange(0, BLOCK)) < n_x)
    tl.store(loss_ptr + pid, tl.sum(mse_acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        n_x = x.numel()
        n_target = target.numel()
        dev = x.device

        out = torch.empty(x.shape, dtype=torch.bool, device=dev)
        BLOCK = 128
        nprog = triton.cdiv(n_x, BLOCK)
        part = torch.empty(nprog, dtype=torch.float32, device=dev)
        _combined_kernel[(nprog,)](x, target, out, part, n_x, n_target,
                                   BLOCK=BLOCK)
        loss = part.sum() / n_x
        return out, loss
