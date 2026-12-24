import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(x_ptr, cond_ptr, out_ptr,
                       diag_dim, stride_xm,
                       diag_val, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < diag_dim
    # diagonal element i,i lives at row-major offset i * stride_xm + i
    x_off = offs * stride_xm + offs
    diag = tl.load(x_ptr + x_off, mask=mask, other=0.0)
    cond = tl.load(cond_ptr + offs, mask=mask, other=0)
    res = tl.where(cond, diag, diag_val)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        diag_dim = x.shape[0]
        stride_xm = x.stride(0)
        result = torch.empty(diag_dim, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(diag_dim, BLOCK_SIZE),)
        _diag_where_kernel[grid](
            x, condition, result,
            diag_dim, stride_xm,
            self.diag_val, BLOCK_SIZE=BLOCK_SIZE,
        )
        return result
