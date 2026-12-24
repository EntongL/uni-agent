import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_tril_kernel(x_ptr, out_ptr, M, N):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # Load the full row
    cols = tl.arange(0, N)
    x = tl.load(base + cols)
    # Softmax along dim=1
    x_max = tl.max(x, 0)
    exp_x = tl.exp(x - x_max)
    sum_exp = tl.sum(exp_x, 0)
    softmax = exp_x / sum_exp
    # Lower triangular mask: keep where col <= row
    mask = (cols <= row).to(softmax.dtype)
    out = softmax * mask
    tl.store(out_ptr + row * N + cols, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        _softmax_tril_kernel[(M,)](x, out, M, N)
        return out
