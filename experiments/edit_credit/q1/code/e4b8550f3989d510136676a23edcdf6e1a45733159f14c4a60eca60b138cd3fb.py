import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_diag_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # x is (M, N). Compute cumsum along dim=0, then take the diagonal.
    # diagonal element i = sum of x[0, i] + x[1, i] + ... + x[i, i]
    i = tl.program_id(0)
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
        D = M if M < N else N
        out = torch.empty(D, device=x.device, dtype=x.dtype)
        BLOCK = M if M > N else N
        _cumsum_diag_kernel[(D,)](x, out, M, N, BLOCK=BLOCK)
        return out
