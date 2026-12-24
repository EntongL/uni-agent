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
        shape = x.shape
        d = self.dim
        ndim = x.dim()
        if d < 0:
            d = ndim + d
        N = shape[d]
        outer = torch.prod(torch.tensor(shape[:d], dtype=torch.int64)) if d > 0 else 1
        inner = torch.prod(torch.tensor(shape[d + 1:], dtype=torch.int64)) if d + 1 < ndim else 1
        y = torch.empty(shape, device=x.device, dtype=self.dtype)
        xflat = x.view(int(outer), N, int(inner))
        yflat = y.view(int(outer), N, int(inner))
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_sub_kernel[(int(outer),)](xflat, yflat, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
