import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(
    x_ptr, out_ptr, N, DIAG, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0)
    result = tl.logical_not(vals != 0)
    # tril with diagonal=DIAG: keep element if col - row <= DIAG
    keep = (cols - row) <= DIAG
    result = tl.where(keep, result, False)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        BLOCK = triton.next_power_of_2(N)
        _logical_not_tril_kernel[(N,)](
            x, out, N, self.input_dim, BLOCK=BLOCK
        )
        return out
