import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    a = tl.math.acos(x)
    result = tl.math.isnan(a).to(Out.dtype.element_ty)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _acos_isnan_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
