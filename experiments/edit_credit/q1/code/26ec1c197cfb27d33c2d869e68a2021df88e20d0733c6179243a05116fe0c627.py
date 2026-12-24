import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(x_ptr, out_ptr, N, threshold, BLOCK: tl.constexpr, CB: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    for ci in range(0, N, CB):
        i = ci + tl.arange(0, CB)
        imask = i < N
        vi = tl.load(x_ptr + base + i, mask=imask, other=float('inf'))
        rank = tl.zeros([CB], dtype=tl.int32)
        for cj in range(0, N, CB):
            j = cj + tl.arange(0, CB)
            jmask = j < N
            vj = tl.load(x_ptr + base + j, mask=jmask, other=float('inf'))
            less = (vj[None, :] < vi[:, None]).to(tl.int32)
            eq = (vj[None, :] == vi[:, None])
            idx_less = (j[None, :] < i[:, None])
            rank += tl.sum(less, axis=1) + tl.sum((eq & idx_less).to(tl.int32), axis=1)
        result = tl.maximum(i.to(tl.float32) - threshold, 0.0)
        tl.store(out_ptr + base + rank, result, mask=imask)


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
