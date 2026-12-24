import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(
    x_ptr, out_ptr, n_cols,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col_off = tl.arange(0, BLOCK)
    mask = col_off < n_cols
    row_ptr = x_ptr + row * n_cols
    x = tl.load(row_ptr + col_off, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    out = exp / tl.sum(exp, axis=0)
    tl.store(out_ptr + row * n_cols + col_off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.dim = input_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # softmax along self.dim
        rows = x.view(-1, shape[-1]) if self.dim == len(shape) - 1 else None
        out = torch.empty_like(x)
        if self.dim == len(shape) - 1:
            n_cols = shape[-1]
            n_rows = x.numel() // n_cols
            BLOCK = triton.next_power_of_2(n_cols)
            _softmax_row_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        else:
            # generic fallback: apply along arbitrary dim by flattening
            # move target dim to last, then run row softmax
            perm = list(range(len(shape)))
            perm[self.dim], perm[-1] = perm[-1], perm[self.dim]
            inv = list(range(len(shape)))
            inv[self.dim], inv[-1] = inv[-1], inv[self.dim]
            permuted = x.permute(perm).contiguous()
            n_cols = permuted.shape[-1]
            n_rows = permuted.numel() // n_cols
            BLOCK = triton.next_power_of_2(n_cols)
            out_perm = torch.empty_like(permuted)
            _softmax_row_kernel[(n_rows,)](permuted, out_perm, n_cols, BLOCK=BLOCK)
            out = out_perm.permute(inv).contiguous()
        return out
