import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(x_ptr, out_ptr, N, threshold, BLOCK: tl.constexpr, CB: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + base + offs, mask=mask, other=float('inf'))
    # rank of each element i = count of j with (vals[j] < vals[i]) or (vals[j]==vals[i] and j<i)
    # compute in chunks over j to keep the pairwise matrix small
    rank = tl.zeros([BLOCK], dtype=tl.int32)
    for c in range(0, N, CB):
        j = c + tl.arange(0, CB)
        jmask = j < N
        vj = tl.load(x_ptr + base + j, mask=jmask, other=float('inf'))
        less = (vj[None, :] < vals[:, None]).to(tl.int32)
        eq = (vj[None, :] == vals[:, None])
        idx_less = (j[None, :] < offs[:, None])
        rank += tl.sum(less, axis=1) + tl.sum((eq & idx_less).to(tl.int32), axis=1)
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
            x, out, N, self.relu_threshold, BLOCK=N, CB=64,
        )
        return out
