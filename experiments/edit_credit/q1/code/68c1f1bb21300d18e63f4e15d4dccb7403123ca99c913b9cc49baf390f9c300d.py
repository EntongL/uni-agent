import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_diag_kernel(x_ptr, t1_ptr, t2_ptr, t3_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t1 = tl.load(t1_ptr + offs, mask=mask, other=0.0)
    t2 = tl.load(t2_ptr + offs, mask=mask, other=0.0)
    t3 = tl.load(t3_ptr + offs, mask=mask, other=0.0)
    c = t2 + t3
    d = x + t1
    rows = tl.arange(0, BLOCK)[:, None]
    cols = tl.arange(0, BLOCK)[None, :]
    result = c[None, :] + tl.where(rows == cols, d[:, None], 0.0)
    tl.store(out_ptr + rows * N + cols, result, mask=(rows < N) & (cols < N))


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2, shape3):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))
        self.tensor3 = nn.Parameter(torch.randn(shape3))

    def forward(self, x):
        N = x.shape[0]
        out = torch.empty((N, N), dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(N))
        _add_diag_kernel[(1,)](
            x, self.tensor1, self.tensor2, self.tensor3, out, N, BLOCK=BLOCK
        )
        return out
