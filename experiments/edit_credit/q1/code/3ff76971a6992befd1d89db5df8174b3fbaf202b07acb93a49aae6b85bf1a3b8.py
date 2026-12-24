import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, n_elements,
                     dividend, divisor,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    for off in tl.range(block_start, n_elements, num_progs * BLOCK_SIZE):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        # fmod with C/truncation semantics (sign of x), robust to negatives:
        # r = x - trunc(x/d) * d, computed via integer division.
        q = (x.to(tl.int32)) // (dividend.to(tl.int32))
        r = x - q.to(x.dtype) * dividend
        ge = (r >= divisor).to(tl.int32)
        tl.store(out_ptr + off, ge, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.int32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _fmod_ge_kernel[grid](x, out, n_elements, self.dividend, self.divisor,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
