import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_axis_kernel(X, Out, L, stride_row, stride_col,
                        BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < L
    base = X + row * stride_row + offs * stride_col
    obase = Out + row * stride_row + offs * stride_col
    x = tl.load(base, mask=mask, other=0.0).to(tl.float32)
    y = tl.cumsum(x, axis=0) - 1.0
    tl.store(obase, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if self.dim < 0:
            self.dim = x.dim() + self.dim
        if x.dim() == 1:
            dim = self.dim % 1
            L = x.numel()
            out = torch.empty_like(x, dtype=self.dtype)
            BLOCK = triton.next_power_of_2(max(1, L))
            _cumsum_axis_kernel[(1,)](x, out, L, 0, 1, BLOCK=BLOCK)
        else:
            if self.dim == x.dim() - 1:
                row, L = x.shape
                rs, cs = x.stride(0), x.stride(1)
                grid = (row,)
            else:
                L, row = x.shape
                rs, cs = x.stride(1), x.stride(0)
                grid = (row,)
            out = torch.empty_like(x, dtype=self.dtype)
            BLOCK = triton.next_power_of_2(max(1, L))
            _cumsum_axis_kernel[grid](x, out, L, rs, cs, BLOCK=BLOCK)
        return out
