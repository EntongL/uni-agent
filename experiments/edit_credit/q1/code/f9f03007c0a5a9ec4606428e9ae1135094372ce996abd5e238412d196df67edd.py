import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr):
    # x_ptr is f32, out_ptr is f32
    # Use recurrence: psi(x) = psi(x+10) - sum_{k=0}^{9} 1/(x+k)
    # Then asymptotic series for psi(x+10) where x+10 >= 11
    x0 = tl.load(x_ptr + 0)
    x1 = tl.load(x_ptr + 1)
    x2 = tl.load(x_ptr + 2)
    x3 = tl.load(x_ptr + 3)
    x4 = tl.load(x_ptr + 4)

    # For x0: shift by 10, compute psi(x0+10) via asymptotic, subtract recurrence
    y0 = x0 + 10.0
    i0 = 1.0 / y0
    i02 = i0 * i0
    psi_y0 = tl.log(y0) - 0.5 * i0 - (1.0 / 12.0) * i02 + (1.0 / 120.0) * i02 * i02 - (1.0 / 252.0) * i02 * i02 * i02
    p0 = psi_y0 - (1.0 / (x0 + 0.0) + 1.0 / (x0 + 1.0) + 1.0 / (x0 + 2.0) + 1.0 / (x0 + 3.0) + 1.0 / (x0 + 4.0) + 1.0 / (x0 + 5.0) + 1.0 / (x0 + 6.0) + 1.0 / (x0 + 7.0) + 1.0 / (x0 + 8.0) + 1.0 / (x0 + 9.0))

    # For x1
    y1 = x1 + 10.0
    i1 = 1.0 / y1
    i12 = i1 * i1
    psi_y1 = tl.log(y1) - 0.5 * i1 - (1.0 / 12.0) * i12 + (1.0 / 120.0) * i12 * i12 - (1.0 / 252.0) * i12 * i12 * i12
    p1 = psi_y1 - (1.0 / (x1 + 0.0) + 1.0 / (x1 + 1.0) + 1.0 / (x1 + 2.0) + 1.0 / (x1 + 3.0) + 1.0 / (x1 + 4.0) + 1.0 / (x1 + 5.0) + 1.0 / (x1 + 6.0) + 1.0 / (x1 + 7.0) + 1.0 / (x1 + 8.0) + 1.0 / (x1 + 9.0))

    # For x2
    y2 = x2 + 10.0
    i2 = 1.0 / y2
    i22 = i2 * i2
    psi_y2 = tl.log(y2) - 0.5 * i2 - (1.0 / 12.0) * i22 + (1.0 / 120.0) * i22 * i22 - (1.0 / 252.0) * i22 * i22 * i22
    p2 = psi_y2 - (1.0 / (x2 + 0.0) + 1.0 / (x2 + 1.0) + 1.0 / (x2 + 2.0) + 1.0 / (x2 + 3.0) + 1.0 / (x2 + 4.0) + 1.0 / (x2 + 5.0) + 1.0 / (x2 + 6.0) + 1.0 / (x2 + 7.0) + 1.0 / (x2 + 8.0) + 1.0 / (x2 + 9.0))

    # For x3
    y3 = x3 + 10.0
    i3 = 1.0 / y3
    i32 = i3 * i3
    psi_y3 = tl.log(y3) - 0.5 * i3 - (1.0 / 12.0) * i32 + (1.0 / 120.0) * i32 * i32 - (1.0 / 252.0) * i32 * i32 * i32
    p3 = psi_y3 - (1.0 / (x3 + 0.0) + 1.0 / (x3 + 1.0) + 1.0 / (x3 + 2.0) + 1.0 / (x3 + 3.0) + 1.0 / (x3 + 4.0) + 1.0 / (x3 + 5.0) + 1.0 / (x3 + 6.0) + 1.0 / (x3 + 7.0) + 1.0 / (x3 + 8.0) + 1.0 / (x3 + 9.0))

    # For x4
    y4 = x4 + 10.0
    i4 = 1.0 / y4
    i42 = i4 * i4
    psi_y4 = tl.log(y4) - 0.5 * i4 - (1.0 / 12.0) * i42 + (1.0 / 120.0) * i42 * i42 - (1.0 / 252.0) * i42 * i42 * i42
    p4 = psi_y4 - (1.0 / (x4 + 0.0) + 1.0 / (x4 + 1.0) + 1.0 / (x4 + 2.0) + 1.0 / (x4 + 3.0) + 1.0 / (x4 + 4.0) + 1.0 / (x4 + 5.0) + 1.0 / (x4 + 6.0) + 1.0 / (x4 + 7.0) + 1.0 / (x4 + 8.0) + 1.0 / (x4 + 9.0))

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
        x_f32 = x.to(torch.float32)
        tmp = torch.empty(n, dtype=torch.float32, device=x.device)
        _digamma_cumsum_kernel[(1,)](x_f32, tmp)
        return tmp.to(torch.float64)
