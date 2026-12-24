import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_hardswish_kernel(x_ptr, out_ptr, C, topk_k,
                           BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    x = x_ptr + row * C
    # gather all C values for this row
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    vals = tl.load(x + cols, mask=mask, other=float('-inf'))
    # we need topk_k largest values; find them iteratively
    result = tl.zeros([topk_k], dtype=vals.dtype)
    remaining = vals
    for k in tl.range(0, topk_k):
        m = tl.max(remaining)
        result = tl.where(tl.arange(0, topk_k) == k, m, result)
        remaining = tl.where(remaining == m, float('-inf'), remaining)
    # hardswish on each of the topk values
    # hardswish(x) = x * relu6(x + 3) / 6
    hs = result * tl.maximum(tl.minimum(result + 3, 6), 0) / 6
    out_cols = tl.arange(0, topk_k)
    tl.store(out_ptr + row * topk_k + out_cols, hs)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        C = shape[-1]
        flat = x.reshape(-1, C)
        rows = flat.shape[0]
        out = torch.empty((rows, self.topk_k), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        _topk_hardswish_kernel[(rows,)](flat, out, C, self.topk_k,
                                        BLOCK_C=BLOCK_C)
        return out.reshape(shape[:-1] + (self.topk_k,))
