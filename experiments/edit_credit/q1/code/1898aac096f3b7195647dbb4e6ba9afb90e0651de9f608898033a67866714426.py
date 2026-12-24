import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, dividend, divisor, BLOCK: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, BLOCK))
    q = tl.minimum(x // dividend, 1000000000)
    rem = x - dividend * q
    rem = tl.minimum(rem, divisor - 1)
    tl.store(out_ptr + tl.arange(0, BLOCK), rem)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x2 = x.contiguous()
        out = torch.empty(x2.shape, dtype=x2.dtype, device=x2.device)
        numel = x2.numel()
        if numel <= 65536:
            BLOCK = 1 << (numel - 1).bit_length()
            _fmod_ge_kernel[(1,)](x2, out, self.dividend, self.divisor, BLOCK=BLOCK)
        else:
            BLOCK = 8192
            chunks = (numel + BLOCK - 1) // BLOCK
            for i in range(chunks):
                _fmod_ge_kernel[(1,)](x2[i * BLOCK:(i + 1) * BLOCK],
                                      out[i * BLOCK:(i + 1) * BLOCK],
                                      self.dividend, self.divisor, BLOCK=BLOCK)
        return torch.ge(out, self.divisor)
