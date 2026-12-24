import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_log1p_kernel(x_ptr, out_ptr, count_ptr, shape0, shape1, shape2, epsilon, BLOCK: tl.constexpr):
    # x is a 3D tensor of shape (shape0, shape1, shape2), contiguous.
    # torch.nonzero(x) returns coordinates (i, j, k) for each nonzero element,
    # shape (N, 3). Then log1p is applied elementwise to those coordinates.
    n = shape0 * shape1 * shape2
    offs = tl.arange(0, BLOCK)
    total = tl.zeros((), dtype=tl.int32)
    for start in range(0, n, BLOCK):
        idx = start + offs
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        nz = x != 0
        i = idx // (shape1 * shape2)
        j = (idx // shape2) % shape1
        k = idx % shape2
        cnt = tl.cumsum(nz.to(tl.int32), axis=0)
        out_row = cnt - 1
        oi = out_row * 3
        tl.store(out_ptr + oi, tl.log(i.to(tl.float32) + 1.0 + epsilon), mask=nz)
        tl.store(out_ptr + oi + 1, tl.log(j.to(tl.float32) + 1.0 + epsilon), mask=nz)
        tl.store(out_ptr + oi + 2, tl.log(k.to(tl.float32) + 1.0 + epsilon), mask=nz)
        total += tl.sum(nz.to(tl.int32), axis=0)
    tl.store(count_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x):
        x = x.contiguous()
        s0, s1, s2 = x.shape
        n = x.numel()
        out = torch.empty(n * 3, dtype=torch.float32, device=x.device)
        count = torch.empty(1, dtype=torch.int32, device=x.device)
        BLOCK = 128
        grid = (1,)
        _nonzero_log1p_kernel[grid](x, out, count, s0, s1, s2, self.epsilon, BLOCK=BLOCK)
        return out[: count.to(torch.int64) * 3]
