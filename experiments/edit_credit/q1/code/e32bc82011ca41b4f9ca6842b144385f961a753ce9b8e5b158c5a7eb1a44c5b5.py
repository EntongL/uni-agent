import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_diag_kernel(x_ptr, out_ptr, M, N, dim, BLOCK: tl.constexpr):
    # x is (M, N). cumsum along `dim`, then take the diagonal.
    # diagonal element i = cumsum of x[i, :] up to i (dim=1)
    # or cumsum of x[:, i] up to i (dim=0).
    i = tl.program_id(0)
    if dim == 1:
        # sum over columns 0..i of row i
        offs = tl.arange(0, BLOCK)
        mask = offs <= i
        vals = tl.load(x_ptr + i * N + offs, mask=mask, other=0.0)
        result = tl.sum(vals)
    else:
        # sum over rows 0..i of column i
        offs = tl.arange(0, BLOCK)
        mask = offs <= i
        vals = tl.load(x_ptr + offs * N + i, mask=mask, other=0.0)
        result = tl.sum(vals)
    tl.store(out_ptr + i, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        D = min(M, N)
        out = torch.empty(D, device=x.device, dtype=x.dtype)
        BLOCK = max(M, N)
        _cumsum_diag_kernel[(D,)](x, out, M, N, self.dim, BLOCK=BLOCK)
        return out
