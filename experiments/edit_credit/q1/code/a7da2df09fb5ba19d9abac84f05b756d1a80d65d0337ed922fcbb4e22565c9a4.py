import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, out_values_ptr, out_indices_ptr, N: tl.constexpr, k: tl.constexpr, min_val, max_val):
    # Each program handles one row of x (row length N)
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + offs)

    # Compute the descending rank of each element.
    # rank[j] = number of elements m with vals[m] > vals[j],
    #          plus ties broken by smaller index (m < j).
    # This matches torch.topk ordering for distinct values.
    greater = (vals[None, :] > vals[:, None]).to(tl.int32)
    tie_less = ((vals[None, :] == vals[:, None]) & (offs[None, :] < offs[:, None])).to(tl.int32)
    rank = tl.sum(greater + tie_less, axis=1)  # [N], rank 0 = largest

    for i in range(k):
        sel = (rank == i).to(tl.float32)
        value = tl.sum(sel * vals)
        idx = tl.sum((rank == i).to(tl.int32) * offs)
        clipped = tl.minimum(tl.maximum(value, min_val), max_val)
        tl.store(out_values_ptr + row * k + i, clipped)
        tl.store(out_indices_ptr + row * k + i, idx)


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
