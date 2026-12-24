import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(X, OutValues, OutIndices, N, K, min_val, max_val,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(X + base + cols, mask=mask, other=float('-inf'))

    for k in range(K):
        max_val = tl.max(vals)
        max_idx = tl.argmax(vals, axis=0)
        clipped = tl.minimum(tl.maximum(max_val, min_val), max_val)
        tl.store(OutValues + row * K + k, clipped)
        tl.store(OutIndices + row * K + k, max_idx)
        vals = tl.where(cols == max_idx, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        shape = x.shape
        N = shape[-1]
        rows = x.numel() // N
        x_flat = x.reshape(rows, N)

        out_values = torch.empty((rows, self.k), dtype=x.dtype, device=x.device)
        out_indices = torch.empty((rows, self.k), dtype=torch.int64, device=x.device)

        BLOCK = triton.next_power_of_2(N)
        grid = (rows,)
        _topk_clip_kernel[grid](
            x_flat, out_values, out_indices, N, self.k,
            self.min_val, self.max_val,
            BLOCK=BLOCK,
        )

        return out_values.reshape(shape[:-1] + (self.k,)), out_indices.reshape(shape[:-1] + (self.k,))
