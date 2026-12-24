import torch
import triton
import triton.language as tl


@triton.jit
def _row_topk_clip_kernel(x_ptr, val_out, idx_out, n_rows, n_cols, K,
                          min_val, max_val, BLOCK_SIZE: tl.constexpr):
    """Per-row top-k (descending, like torch.topk on a 2-D tensor over dim=-1)
    followed by clipping.

    One program per row. Iteratively finds the running argmax within the row,
    records its (clipped) value and the column index, masks that column to -inf,
    and repeats K times.
    """
    row = tl.program_id(0)
    base = x_ptr + row * n_cols

    offs = tl.arange(0, BLOCK_SIZE)
    col_mask = offs < n_cols
    vals = tl.load(base + offs, mask=col_mask, other=float('-inf'))

    for i in range(K):
        cur_max = tl.max(vals, 0)
        cur_col = tl.argmax(vals, 0)
        clipped = tl.minimum(tl.maximum(cur_max, min_val), max_val)
        out_pos = row * K + i
        tl.store(val_out + out_pos, clipped)
        tl.store(idx_out + out_pos, cur_col)
        vals = tl.where(offs == cur_col, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        if x.dim() == 1:
            x2 = x.unsqueeze(0)
            was_1d = True
        else:
            x2 = x
            was_1d = False

        x2 = x2.contiguous()
        n_rows, n_cols = x2.shape

        val_out = torch.empty((n_rows, self.k), dtype=x2.dtype, device=x2.device)
        idx_out = torch.empty((n_rows, self.k), dtype=torch.int64, device=x2.device)

        # next_power_of_2 requires an argument >= 1; guard against an empty row
        # without using the min()/max() builtins.
        n = n_cols if n_cols >= 1 else 1
        BLOCK_SIZE = triton.next_power_of_2(n)
        _row_topk_clip_kernel[(n_rows,)](
            x2, val_out, idx_out, n_rows, n_cols, self.k,
            self.min_val, self.max_val, BLOCK_SIZE=BLOCK_SIZE,
        )

        if was_1d:
            return val_out[0], idx_out[0]
        return val_out, idx_out


def get_inputs():
    x = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8],
                      [0.9, 1.0, 1.1, 1.2], [1.3, 1.4, 1.5, 1.6]])
    return [x]


def get_init_inputs():
    k = 2
    min_val = 0.5
    max_val = 1.0
    return [k, min_val, max_val]
