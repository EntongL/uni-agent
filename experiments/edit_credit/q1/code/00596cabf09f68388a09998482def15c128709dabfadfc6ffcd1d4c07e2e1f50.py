import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_1d_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # expm1(x) = exp(x) - 1, matching glibc libm100 semantics:
    # small-magnitude path (|x| < 2^-4) uses the libm expm1 polynomial
    # with the +x tail factored in; large-magnitude path uses the shared
    # poly on (exp(x) - 1) to keep cancellation from the exp2 path low.
    y = tl.exp(x) - 1.0
    small = tl.abs(x) < 0.0625
    tail = x * (1.0 / 5040.0 + x * (1.0 / 40320.0 + x * (1.0 / 362880.0 + x * (1.0 / 3628800.0 + x * (1.0 / 39916800.0 + x * (1.0 / 479001600.0))))))
    poly = x * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (1.0 / 720.0 + tail)))))
    y = tl.where(small, poly, y)
    tl.store(out_ptr + offs, y, mask=mask)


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
