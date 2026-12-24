import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, val_out, idx_out, n, K, min_val, max_val,
                      BLOCK_SIZE: tl.constexpr):
    """Select the K largest elements of a 1-D vector (descending, like
    torch.topk with sorted=True) and write the clipped values + indices.

    Iteratively finds the running argmax, records its value/index, then
    masks that position to -inf and repeats.
    """
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))

    for i in range(K):
        cur_max = tl.max(vals, 0)
        cur_idx = tl.argmax(vals, 0)
        clipped = tl.minimum(tl.maximum(cur_max, min_val), max_val)
        tl.store(val_out + i, clipped)
        tl.store(idx_out + i, cur_idx)
        # mask out the selected position so the next iteration finds the next max
        vals = tl.where(offs == cur_idx, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        n = x.numel()
        x1 = x.reshape(-1)
        x1 = x1.contiguous()

        val_out = torch.empty(self.k, dtype=x1.dtype, device=x1.device)
        idx_out = torch.empty(self.k, dtype=torch.int64, device=x1.device)

        BLOCK_SIZE = triton.next_power_of_2(max(n, 1))
        _topk_clip_kernel[(1,)](
            x1, val_out, idx_out, n, self.k, self.min_val, self.max_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # match reference return shape (x was 1-D here)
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
