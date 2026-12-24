import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(cond_ptr, x_ptr, out_ptr,
                        diag_val,
                        n_cond, x_rows, x_cols,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    cond_mask = offs < n_cond
    # x_rows * x_cols is the diagonal length of the (square) matrix x
    diag_mask = offs < x_rows * x_cols
    mask = cond_mask & diag_mask
    x_idx = offs * (x_cols + 1)
    val = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
    c = tl.load(cond_ptr + offs, mask=cond_mask, other=0)
    res = tl.where(c, val, diag_val)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_dim = diag_dim
        self.diag_val = diag_val

    def forward(self, condition, x):
        condition = condition.contiguous()
        x = x.contiguous()
        n_cond = condition.numel()
        x_rows, x_cols = x.shape[0], x.shape[1]
        diag_len = min(x_rows, x_cols)
        out_len = max(n_cond, diag_len)
        out = torch.empty((out_len,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(1, triton.next_power_of_2(out_len))
        _diag_where_kernel[(1,)](
            condition, x, out,
            self.diag_val,
            n_cond, x_rows, x_cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
