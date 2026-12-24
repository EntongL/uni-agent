import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, A, C, B: tl.constexpr):
    pid = tl.program_id(0)
    a = pid // C
    c = pid % C
    offs = tl.arange(0, B)
    x = tl.load(x_ptr + (a * B + offs) * C + c)
    m = tl.min(x, axis=0)
    tl.store(out_ptr + pid, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        a, b, c = x.shape
        out = torch.empty((a, c), dtype=x.dtype, device=x.device)
        grid = (a * c,)
        _min_mul_kernel[grid](x, out, a, c, B=b)
        return out
