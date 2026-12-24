import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(x_ptr, out_ptr, N: tl.constexpr):
    # each program handles one batch element of N x N
    b = tl.program_id(0)
    rows = tl.arange(0, N)
    cols = tl.arange(0, N)
    x = tl.load(x_ptr + b * N * N + rows[:, None] * N + cols[None, :])
    mask = rows[:, None] >= cols[None, :]
    x = tl.where(mask, x, 0.0)
    result = tl.sign(x)
    tl.store(out_ptr + b * N * N + rows[:, None] * N + cols[None, :], result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        batch = x.shape[0]
        _tril_sign_kernel[(batch,)](x, out, N)
        return out
