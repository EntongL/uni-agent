import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clamp_min_kernel(
    x_ptr, out_ptr,
    N, min_val,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=float('-inf'))

    # Iteratively select the top K values (descending), like torch.topk.
    for i in tl.static_range(K):
        m = tl.max(vals)
        # store clamped value
        tl.store(out_ptr + row * K + i, tl.maximum(m, min_val))
        # remove the selected max by masking it out
        vals = tl.where(vals == m, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        N = shape[-1]
        rows = int(torch.prod(torch.tensor(shape[:-1]))) if len(shape) > 1 else 1
        out = torch.empty((rows, self.k), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _topk_clamp_min_kernel[(rows,)](
            x, out, N, self.min_val,
            K=self.k,
            BLOCK_N=BLOCK_N,
        )
        return out.reshape(shape[:-1] + (self.k,))
