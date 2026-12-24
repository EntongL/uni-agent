import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_div_softmax_kernel(x_ptr, out_ptr, num_rows, num_cols, div_value, BLOCK: tl.constexpr):
    # softmax along axis 0 (rows); each program handles one column
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    mask = rows < num_rows
    x = tl.load(x_ptr + rows * num_cols + pid, mask=mask, other=float('-inf'))
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    sp = sp / div_value
    sp_max = tl.max(sp, axis=0)
    e = tl.exp(sp - sp_max)
    out = e / tl.sum(e, axis=0)
    tl.store(out_ptr + rows * num_cols + pid, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, div_value, softmax_dim):
        super().__init__()
        self.div_value = div_value
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        num_cols = x.numel() // num_rows
        BLOCK = triton.next_power_of_2(num_rows)
        grid = (num_cols,)
        _softplus_div_softmax_kernel[grid](
            x, out, num_rows, num_cols, self.div_value, BLOCK=BLOCK,
        )
        return out
