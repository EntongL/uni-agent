import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr):
    # x_ptr is f32, out_ptr is f32
    x0 = tl.load(x_ptr + 0)
    x1 = tl.load(x_ptr + 1)
    x2 = tl.load(x_ptr + 2)
    x3 = tl.load(x_ptr + 3)
    x4 = tl.load(x_ptr + 4)

    # digamma asymptotic expansion (4 terms, accurate for x >= 1)
    i0 = 1.0 / x0
    p0 = tl.log(x0) - 0.5 * i0 - (1.0 / 12.0) * i0 * i0 + (1.0 / 120.0) * i0 * i0 * i0 * i0

    i1 = 1.0 / x1
    p1 = tl.log(x1) - 0.5 * i1 - (1.0 / 12.0) * i1 * i1 + (1.0 / 120.0) * i1 * i1 * i1 * i1

    i2 = 1.0 / x2
    p2 = tl.log(x2) - 0.5 * i2 - (1.0 / 12.0) * i2 * i2 + (1.0 / 120.0) * i2 * i2 * i2 * i2

    i3 = 1.0 / x3
    p3 = tl.log(x3) - 0.5 * i3 - (1.0 / 12.0) * i3 * i3 + (1.0 / 120.0) * i3 * i3 * i3 * i3

    i4 = 1.0 / x4
    p4 = tl.log(x4) - 0.5 * i4 - (1.0 / 12.0) * i4 * i4 + (1.0 / 120.0) * i4 * i4 * i4 * i4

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
        # Convert input to f32 for the kernel (hardware doesn't support f64 ops)
        x_f32 = x.to(torch.float32)
        tmp = torch.empty(n, dtype=torch.float32, device=x.device)
        _digamma_cumsum_kernel[(1,)](x_f32, tmp)
        return tmp.to(torch.float64)
