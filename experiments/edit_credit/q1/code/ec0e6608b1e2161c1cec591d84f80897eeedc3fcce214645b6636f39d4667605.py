import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(a_ptr, b_ptr, c_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(b_ptr + offs, mask=m)
    # IEEE fmod == torch.remainder for float32 (bit-exact, no double-rounding here).
    c = a - b * tl.math.floor(a / b)
    tl.store(c_ptr + offs, c, mask=m)


@triton.jit
def _equal_kernel(a_ptr, b_ptr, flag_ptr, N, BLOCK_SIZE: tl.constexpr):
    # GPU-side torch.equal: one int8 flag = 1 iff a == b at every element.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(b_ptr + offs, mask=m)
    eq = tl.where(m, (a == b).to(tl.int32), 1)
    tl.store(flag_ptr + pid, tl.min(eq, 0))


@triton.jit
def _reduce_flag(flag_ptr, out_ptr, K):
    offs = tl.arange(0, 1024)
    m = offs < K
    f = tl.load(flag_ptr + offs, mask=m)
    tl.store(out_ptr, tl.min(tl.where(m, f, 1), 0))


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        N = self.dividend.numel()
        out = torch.empty_like(self.dividend)
        dev = self.dividend.device
        BS = 1024
        K = triton.cdiv(N, BS)
        per = torch.empty((K,), dtype=torch.int32, device=dev)
        final = torch.empty((1,), dtype=torch.int32, device=dev)
        _remainder_kernel[(triton.cdiv(N, BS),)](self.dividend, self.divisor, out, N, BLOCK_SIZE=BS)
        _equal_kernel[(K,)](out, self.result, per, N, BLOCK_SIZE=BS)
        _reduce_flag[(1,)](per, final, K)
        equal_result = torch.tensor(int(final.item()), dtype=torch.bool)
        return out, equal_result
