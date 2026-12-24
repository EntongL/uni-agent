import torch
import triton
import triton.language as tl


@triton.jit
def _tan_fmod_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.sin(x) / tl.cos(x)
    d = tl.full([BLOCK], divisor, dtype=x.dtype)
    q = y / d
    # truncation toward zero: floor(q) + 1 when q is negative and non-integer
    q_trunc = tl.floor(q)
    q_trunc = tl.where((q < 0) & (q != q_trunc), q_trunc + 1, q_trunc)
    y = y - q_trunc * d
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _tan_fmod_kernel[grid](x, out, n_elements, self.divisor, BLOCK=BLOCK)
        return out
