import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, out_values_ptr, out_indices_ptr, N, k, min_val, max_val):
    # Each program handles one row of x (row length N)
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))

    # Find top-k values and indices via iterative max
    # We'll do k iterations, each finding the current max and masking it out
    # Use a running mask of already-selected positions
    selected = tl.zeros([N], dtype=tl.int1)
    for i in range(k):
        # Mask out already selected
        candidate = tl.where(selected, float('-inf'), vals)
        max_val_cur = tl.max(candidate)
        max_idx = tl.argmax(candidate, axis=0)
        # Store result
        clipped = tl.minimum(tl.maximum(max_val_cur, min_val), max_val)
        tl.store(out_values_ptr + row * k + i, clipped)
        tl.store(out_indices_ptr + row * k + i, max_idx)
        # Mark this index as selected
        selected = tl.where(offs == max_idx, True, selected)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        rows, N = x.shape
        out_values = torch.empty((rows, self.k), device=x.device, dtype=x.dtype)
        out_indices = torch.empty((rows, self.k), device=x.device, dtype=torch.int64)

        grid = (rows,)
        _topk_clip_kernel[grid](
            x, out_values, out_indices, N, self.k, self.min_val, self.max_val,
            num_warps=1,
        )
        return out_values, out_indices
