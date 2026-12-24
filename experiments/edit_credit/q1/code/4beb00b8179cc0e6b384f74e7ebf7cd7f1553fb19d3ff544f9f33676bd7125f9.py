import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(
    x_ptr,
    out_ptr,
    N,          # length of the reduction (cumsum) axis
    K,          # number of rows (elements of the non-reduction axis)
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * N
    acc = 0.0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        cs = tl.cumsum(x, axis=0)
        tl.store(out_ptr + base + offs, (cs - 1.0).to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 1:
            N = x.shape[0]
            K = 1
        elif x.dim() == 2 and self.dim == 1:
            K = x.shape[0]
            N = x.shape[1]
        elif x.dim() == 2 and self.dim == 0:
            # transpose -> cumsum along rows -> transpose back
            x = x.t().contiguous()
            out = torch.empty_like(x)
            K = x.shape[0]
            N = x.shape[1]
            BLOCK = triton.next_power_of_2(N)
            _cumsum_sub_kernel[(K,)](x, out, N, K, BLOCK=BLOCK)
            return out.t().contiguous().to(self.dtype)
        else:
            return torch.cumsum(x, dim=self.dim, dtype=self.dtype) - 1

        BLOCK = triton.next_power_of_2(N)
        _cumsum_sub_kernel[(K,)](x, out, N, K, BLOCK=BLOCK)
        return out.to(self.dtype)
