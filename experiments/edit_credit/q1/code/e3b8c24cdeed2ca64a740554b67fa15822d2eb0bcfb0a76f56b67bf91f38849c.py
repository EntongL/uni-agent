import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    out_ptr,
    eps,
    n_rows,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    x = x.to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = x * rstd
    tl.store(out_ptr + row * N + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ns = self.normalized_shape
        if isinstance(ns, (tuple, list)):
            N = int(ns[-1])
        else:
            N = int(ns)
        x2 = x.reshape(-1, N)
        n_rows = x2.shape[0]
        out = torch.empty_like(x2)
        BLOCK_N = triton.next_power_of_2(N)
        _rmsnorm_kernel[(n_rows,)](
            x2,
            out,
            self.eps,
            n_rows,
            N,
            BLOCK_N=BLOCK_N,
        )
        return out.reshape(x.shape)
