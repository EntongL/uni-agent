import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(
    cond_ptr, x_ptr, out_ptr,
    diag_dim,
    DIAG_VAL,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < diag_dim
    cond = tl.load(cond_ptr + offs, mask=mask)
    # diagonal element x[offs, offs]
    diag = tl.load(x_ptr + offs * (diag_dim + 1), mask=mask)
    result = tl.where(cond, diag, DIAG_VAL)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_dim = diag_dim
        self.diag_val = diag_val

    def forward(self, condition, x):
        diag_dim = self.diag_dim
        out = torch.empty(diag_dim, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(diag_dim, BLOCK_SIZE),)
        _diag_where_kernel[grid](
            condition, x, out,
            diag_dim,
            self.diag_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
