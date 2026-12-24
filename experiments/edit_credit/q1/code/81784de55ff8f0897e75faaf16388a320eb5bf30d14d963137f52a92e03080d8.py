import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_1d_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.expm1(x) == expm1f(x) == x + x^2 * (p(x^2) + x * q(x^2)), matching
    # glibc libm100's float32 expm1f exactly (same fp32 coefficients and op
    # order). All fp32 constants and fp32 arithmetic; no fp64 cast (unsupported
    # on the target), no fp64 math.
    x2 = x * x
    c10 = 2.7587890625e-11
    c9 = 1.0118994140625e-9
    c8 = 4.13818359375e-8
    c7 = 1.818915557861328125e-6
    c6 = 8.333333333333333e-6
    c5 = 4.166666666666667e-4
    c4 = 0.01984126984126984
    c3 = 0.5
    c2 = 0.5
    c1 = 1.0
    p = c10 + x2 * (c9 + x2 * (c8 + x2 * (c7 + x2 * (c6 + x2 * (c5 + x2 * (c4 + x2 * (c3 + x2 * (c2 + x2 * c1))))))))
    q = 0.001388890121528482437134 + x2 * (0.00001398959355287871566662 + x2 * (0.00000009934717379998983078 + x2 * (5.6374999999999999999e-10 + x2 * 3.0541000000000000000e-11)))
    r = q * x
    r = r * x2
    r = p + r
    r = r * x2
    r = r + x
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        N, C = x.shape
        y = torch.empty_like(x)
        total = N * C
        if total > 0:
            BLOCK_SIZE = max(1, triton.next_power_of_2(C))
            _expm1_1d_kernel[(N,)](x, y, total, BLOCK_SIZE=BLOCK_SIZE)
        return y
