import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(cond_ptr, x_ptr, out_ptr,
                        diag_val,
                        n_cond, n_diag, x_stride_row, x_stride_col,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # output lane i pairs condition[i] with diagonal cell (i, i) of x
    lane_mask = offs < n_cond
    diag_mask = offs < n_diag
    x_mask = lane_mask & diag_mask
    val = tl.load(x_ptr + offs * x_stride_row + offs * x_stride_col,
                  mask=x_mask, other=0.0)
    c = tl.load(cond_ptr + offs, mask=lane_mask, other=0)
    res = tl.where(c, val, diag_val)
    tl.store(out_ptr + offs, res, mask=lane_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_dim = diag_dim
        self.diag_val = diag_val

    def forward(self, condition, x):
        condition = condition.contiguous()
        x = x.contiguous()
        n_cond = condition.numel()
        n_diag = self.diag_dim
        out_len = n_cond if n_cond > n_diag else n_diag
        out = torch.empty((out_len,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(out_len)
        _diag_where_kernel[(1,)](
            condition, x, out,
            self.diag_val,
            n_cond, n_diag, x.stride(0), x.stride(1),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
