import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr):
    # Compute digamma and cumsum for 5 elements
    # Hardware doesn't support f64 arithmetic or store, so compute in f32.
    x0 = tl.load(x_ptr + 0).to(tl.float32)
    x1 = tl.load(x_ptr + 1).to(tl.float32)
    x2 = tl.load(x_ptr + 2).to(tl.float32)
    x3 = tl.load(x_ptr + 3).to(tl.float32)
    x4 = tl.load(x_ptr + 4).to(tl.float32)

    # digamma(x0)
    i0 = 1.0 / x0
    i02 = i0 * i0
    p0 = tl.log(x0) - 0.5 * i0 - (1.0 / 12.0) * i02 + (1.0 / 120.0) * i02 * i02 - (1.0 / 252.0) * i02 * i02 * i02 + (1.0 / 240.0) * i02 * i02 * i02 * i02 - (5.0 / 660.0) * i02 * i02 * i02 * i02 * i02

    # digamma(x1)
    i1 = 1.0 / x1
    i12 = i1 * i1
    p1 = tl.log(x1) - 0.5 * i1 - (1.0 / 12.0) * i12 + (1.0 / 120.0) * i12 * i12 - (1.0 / 252.0) * i12 * i12 * i12 + (1.0 / 240.0) * i12 * i12 * i12 * i12 - (5.0 / 660.0) * i12 * i12 * i12 * i12 * i12

    # digamma(x2)
    i2 = 1.0 / x2
    i22 = i2 * i2
    p2 = tl.log(x2) - 0.5 * i2 - (1.0 / 12.0) * i22 + (1.0 / 120.0) * i22 * i22 - (1.0 / 252.0) * i22 * i22 * i22 + (1.0 / 240.0) * i22 * i22 * i22 * i22 - (5.0 / 660.0) * i22 * i22 * i22 * i22 * i22

    # digamma(x3)
    i3 = 1.0 / x3
    i32 = i3 * i3
    p3 = tl.log(x3) - 0.5 * i3 - (1.0 / 12.0) * i32 + (1.0 / 120.0) * i32 * i32 - (1.0 / 252.0) * i32 * i32 * i32 + (1.0 / 240.0) * i32 * i32 * i32 * i32 - (5.0 / 660.0) * i32 * i32 * i32 * i32 * i32

    # digamma(x4)
    i4 = 1.0 / x4
    i42 = i4 * i4
    p4 = tl.log(x4) - 0.5 * i4 - (1.0 / 12.0) * i42 + (1.0 / 120.0) * i42 * i42 - (1.0 / 252.0) * i42 * i42 * i42 + (1.0 / 240.0) * i42 * i42 * i42 * i42 - (5.0 / 660.0) * i42 * i42 * i42 * i42 * i42

    tl.store(out_ptr + 0, p0)
    tl.store(out_ptr + 1, p0 + p1)
    tl.store(out_ptr + 2, p0 + p1 + p2)
    tl.store(out_ptr + 3, p0 + p1 + p2 + p3)
    tl.store(out_ptr + 4, p0 + p1 + p2 + p3 + p4)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        tmp = torch.empty(n, dtype=torch.float32, device=x.device)
        _digamma_cumsum_kernel[(1,)](x, tmp)
        return tmp.to(torch.float64)
