import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(x_ptr, out_ptr, N, threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + base + offs, mask=mask, other=float('inf'))
    # argsort ascending: rank of each element, tie-break by index (stable).
    pairwise_less = vals[None, :] < vals[:, None]
    equal = vals[None, :] == vals[:, None]
    idx_less = (tl.arange(0, BLOCK)[None, :] < tl.arange(0, BLOCK)[:, None])
    rank = tl.sum(pairwise_less.to(tl.int32), axis=1) + tl.sum((equal & idx_less).to(tl.int32), axis=1)
    # out[rank] = relu(index - threshold)
    result = tl.maximum(offs.to(tl.float32) - threshold, 0.0)
    tl.store(out_ptr + base + rank, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.relu_threshold = relu_threshold

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        _argsort_relu_kernel[(x.shape[0],)](
            x, out, N, self.relu_threshold, BLOCK=N,
        )
        return out
