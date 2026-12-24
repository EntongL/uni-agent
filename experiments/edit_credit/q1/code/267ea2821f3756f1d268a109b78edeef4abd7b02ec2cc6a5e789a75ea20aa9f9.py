import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    for tile in range(pid, N, num_progs):
        base = tile.to(tl.int64) * N
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        c = tl.cumsum(x, axis=0)
        c = c - 1.0
        tl.store(Y + base + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(max(1, n))
        _cumsum_sub1_kernel[(256,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
