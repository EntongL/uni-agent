import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(
    x_ptr,
    out_ptr,
    N,          # length of the reduction (cumsum) axis
    K,          # number of rows (elements of the non-reduction axis)
    row_stride,  # distance between consecutive rows in x
    col_stride,  # distance between consecutive elements within a row in x
    out_row_stride,
    out_col_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = x_ptr + row * row_stride
    out_base = out_ptr + row * out_row_stride
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_base + offs * col_stride, mask=mask, other=0.0).to(tl.float32)
        cs = tl.cumsum(x, axis=0)
        tl.store(out_base + offs * out_col_stride, (cs - 1.0).to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            N = x.shape[0]
            K = 1
            x_row = 0
            x_col = 1
        else:
            K = x.shape[0]
            N = x.shape[1]
            x_row = x.stride(0)
            x_col = x.stride(1)

        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _cumsum_sub_kernel[(K,)](
            x, out,
            N, K,
            x_row, x_col,
            out.stride(0) if x.dim() > 1 else 0,
            out.stride(1) if x.dim() > 1 else 1,
            BLOCK=BLOCK,
        )
        return out.to(self.dtype)
