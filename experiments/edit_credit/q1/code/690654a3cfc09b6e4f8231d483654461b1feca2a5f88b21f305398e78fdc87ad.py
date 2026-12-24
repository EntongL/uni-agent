import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(X, OUT, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = x * rstd
    tl.store(OUT + row * N + cols, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            N = 1
            for d in normalized_shape:
                N *= int(d)
        else:
            N = int(normalized_shape)
        self.normalized_shape = N
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = self.normalized_shape
        x = x.contiguous()
        out = torch.empty_like(x)
        rows = x.numel() // N
        BLOCK = triton.next_power_of_2(N)
        _rmsnorm_kernel[(rows,)](
            x, out, N, self.eps, BLOCK=BLOCK, num_warps=4
        )
        return out
