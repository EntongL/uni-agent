import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(X, Out, M, eps, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    x = x.to(tl.float32)
    ss = tl.sum(x * x, axis=0)
    rstd = 1.0 / tl.sqrt(ss / N + eps)
    y = x * rstd
    tl.store(Out + row * N + cols, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, self.normalized_shape[-1])
        M, N = x2.shape
        out = torch.empty_like(x2)
        BLOCK = triton.next_power_of_2(N)
        _rmsnorm_kernel[(M,)](x2, out, M, self.eps, N, BLOCK=BLOCK)
        return [out.reshape(orig_shape)]
