import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    scan = tl.cumsum(
        tl.load(x_ptr + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < N, other=0.0),
        axis=0,
    )
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    while pid * BLOCK < N:
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        tl.store(out_ptr + idx, tl.load(scan + idx) - 1, mask=idx < N)
        pid += nprog


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        _cumsum_sub_kernel[(256,)](x, out, n, BLOCK=256)
        return out
