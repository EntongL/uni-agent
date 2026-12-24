import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(X, Y,
                       N,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + pid * N + offs, mask=mask, other=0.0)
    cs = tl.cumsum(x, axis=0)
    cs = cs - 1.0
    tl.store(Y + pid * N + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        ndim = x.dim()
        d = self.dim
        if d < 0:
            d = ndim + d
        N = x.shape[d]
        outer = 1
        for i in range(d):
            outer *= x.shape[i]
        inner = 1
        for i in range(d + 1, ndim):
            inner *= x.shape[i]
        shape = list(x.shape)
        y = torch.empty(shape, device=x.device, dtype=self.dtype)
        xflat = x.view(outer, N, inner)
        yflat = y.view(outer, N, inner)
        BLOCK_SIZE = max(16, triton.next_power_of_2(N))
        _cumsum_sub_kernel[(outer,)](xflat, yflat, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
