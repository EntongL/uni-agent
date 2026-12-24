import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(
    x_ptr,
    out_ptr,
    outer: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    base = x_ptr + pid * N
    x = tl.load(base + offs, mask=mask, other=0.0)
    cs = tl.cumsum(x, axis=0) - 1.0
    tl.store(out_ptr + pid * N + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[self.dim]
        outer = x.numel() // N
        x = x.reshape(outer, N)
        out = torch.empty_like(x, dtype=self.dtype)
        BLOCK = triton.next_power_of_2(max(N, 1))
        _cumsum_sub_kernel[(outer,)](x, out, outer, N, BLOCK=BLOCK)
        return out.view(x.shape)
