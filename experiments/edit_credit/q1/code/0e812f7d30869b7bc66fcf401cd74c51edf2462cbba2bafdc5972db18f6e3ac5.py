import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_logical_not_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=0.0)
        acc += vals
        result = acc == 0
        tl.store(out_ptr + row * N + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.shape[1]
        grid = (x.shape[0],)
        _cumsum_logical_not_kernel[grid](x, out, N, BLOCK=32)
        return out
