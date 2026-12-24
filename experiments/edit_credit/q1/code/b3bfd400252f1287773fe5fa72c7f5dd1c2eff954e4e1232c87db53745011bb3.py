import torch
import triton
import triton.language as tl


@triton.jit
def _max_sort_kernel(X, OUT_MAX, OUT_SORT,
                     M, N,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = X + row * N
    valid = offs < N

    x = tl.load(base + offs, mask=valid, other=float('-inf'))
    mx = tl.max(x)
    tl.store(OUT_MAX + row, mx)

    # Broadcast compare yields GT[i, j] = x[j] > x[i]
    GT = (x[None, :] > x[:, None])  # GT[a,b] = x[b] > x[a]  => GT[i,j] = x[j] > x[i]
    # count over j (axis 1) for each i: # elements greater than x[i]
    rank_desc = tl.sum(GT.to(tl.int32), 1)  # shape (BLOCK_SIZE,)
    # OUT_SORT[row, rank_desc[i]] = x[i]  -> descending order (distinct values)
    tl.store(OUT_SORT + row * N + rank_desc, x, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, num_inputs):
        super().__init__()
        self.num_inputs = num_inputs

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        max_value = torch.empty((M,), device=x.device, dtype=x.dtype)
        sorted_input = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _max_sort_kernel[(M,)](x, max_value, sorted_input, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return max_value, sorted_input
