import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, out_values_ptr, out_indices_ptr,
                       n_cols, k, min_val, max_val,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    # Load the full row (padded to BLOCK)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    vals = tl.load(base + cols, mask=mask, other=float('-inf'))

    # Iteratively select top-k
    for i in tl.range(0, k):
        # current max
        m = tl.max(vals)
        # index of first occurrence of max
        idx = tl.argmax((vals == m).to(tl.int32), 0)
        tl.store(out_values_ptr + row * k + i, tl.minimum(tl.maximum(m, min_val), max_val))
        tl.store(out_indices_ptr + row * k + i, idx)
        # remove this element
        vals = tl.where(cols == idx, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out_values = torch.empty((n_rows, self.k), dtype=x.dtype, device=x.device)
        out_indices = torch.empty((n_rows, self.k), dtype=torch.int64, device=x.device)
        BLOCK = triton.next_power_of_2(n_cols)
        _topk_clip_kernel[(n_rows,)](
            x, out_values, out_indices,
            n_cols, self.k, self.min_val, self.max_val,
            BLOCK=BLOCK,
        )
        return out_values, out_indices
