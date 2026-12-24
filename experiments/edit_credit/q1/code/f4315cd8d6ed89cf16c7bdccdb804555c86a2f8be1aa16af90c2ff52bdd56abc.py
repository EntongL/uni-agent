import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    c = tl.cumsum(x, axis=0)
    c = c - 1
    tl.store(Y + row * N + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.dim() > 1:
            rows = x.numel() // x.shape[-1]
            x2d = x.view(rows, x.shape[-1])
        else:
            rows = 1
            x2d = x.view(1, x.shape[0])
        N = x2d.shape[-1]
        out = torch.empty_like(x2d, dtype=self.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_sub1_kernel[(rows,)](x2d, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
