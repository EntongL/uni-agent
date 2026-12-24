import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(
    x_ptr,
    out_ptr,
    width,
    k,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * width

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    vals = tl.load(base + cols, mask=mask, other=float("-inf"))

    # NaN handling: NaN must not win the top-k selection (matches torch.topk
    # which treats NaN as not greater than any value).
    vals = tl.where(tl.isnan(vals), float("-inf"), vals)

    # Select the k largest values (duplicates included) via iterative argmax.
    sum_acc = tl.zeros((), dtype=vals.dtype)
    for _ in range(k):
        m = tl.max(vals)
        idx = tl.argmax(vals)
        sum_acc += m
        # Exclude the selected element for the next iteration.
        vals = tl.where(cols == idx, float("-inf"), vals)

    tl.store(out_ptr + row, sum_acc)


def _topk_nansum(x, k):
    # x: [B, W*H]
    B, W = x.shape
    out = torch.empty(B, dtype=x.dtype, device=x.device)

    BLOCK_SIZE = triton.next_power_of_2(W)
    _topk_nansum_kernel[(B,)](x, out, W, k, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        k = self.k
        B, W, H = x.shape
        flat = x.reshape(B, W * H)
        return _topk_nansum(flat, k)
