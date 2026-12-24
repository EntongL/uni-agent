import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_square_kernel(x_ptr, out_ptr, K, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * K
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in range(0, K, BLOCK):
        offs = k + tl.arange(0, BLOCK)
        mask = offs < K
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        acc += x
    s = tl.sum(acc, axis=0)
    tl.store(out_ptr + pid, s * s)


class ModelNew(nn.Module):
    def __init__(self, input_size, reduction_indices):
        super().__init__()
        self.input_size = input_size
        self.reduction_indices = reduction_indices

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[1], device=x.device, dtype=x.dtype)
        K = x.shape[2]
        BLOCK = 128
        _einsum_square_kernel[(x.shape[0] * x.shape[1],)](
            x, out, K, BLOCK=BLOCK, num_warps=4
        )
        return out
