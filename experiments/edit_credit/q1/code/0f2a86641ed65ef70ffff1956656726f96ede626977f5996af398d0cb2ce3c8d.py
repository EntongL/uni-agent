import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _combined_kernel(x_ptr, target_ptr, out_ptr, loss_ptr, n_x, n_target,
                     BLOCK: tl.constexpr):
    # Program 0 performs the full mse reduction and writes the loss scalar.
    if tl.program_id(0) == 0:
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        start = 0
        while start < n_x:
            offs = start + tl.arange(0, BLOCK)
            m = offs < n_x
            x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
            t = tl.load(target_ptr + offs, mask=m, other=0.0).to(tl.float32)
            d = x - t
            acc += d * d
            start += BLOCK
        tl.store(loss_ptr, tl.sum(acc, axis=0))

    # Every program writes its own x-tile of the isin result.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_x
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    found = tl.zeros([BLOCK], dtype=tl.int1)
    for k in range(n_target):
        tv = tl.load(target_ptr + k)
        found = found | (x == tv)
    tl.store(out_ptr + offs, found.to(tl.int8), mask=m)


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
        loss = torch.empty((), dtype=torch.float32, device=dev)
        BLOCK = 128
        nprog = triton.cdiv(n_x, BLOCK)
        _combined_kernel[(nprog,)](x, target, out, loss, n_x, n_target,
                                   BLOCK=BLOCK)
        loss = loss / n_x
        return out, loss
