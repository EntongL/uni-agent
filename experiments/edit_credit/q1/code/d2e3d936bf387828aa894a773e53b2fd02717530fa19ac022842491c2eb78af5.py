import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    while pid * BLOCK < N:
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        tl.store(
            out_ptr + idx,
            tl.cumsum(tl.load(x_ptr + idx, mask=idx < N, other=0.0), axis=0) - 1,
            mask=idx < N,
        )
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
