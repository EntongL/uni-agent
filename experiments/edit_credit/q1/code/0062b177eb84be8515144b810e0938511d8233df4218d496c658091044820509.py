import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel_dim0(X, Out, N, clip_value, BLOCK: tl.constexpr):
    # stack_dimension == 0: output shape (3, M, K), X shape (M, K)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for off in range(pid * BLOCK, N, nprog * BLOCK):
        idx = tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(X + off + idx, mask=mask)
        v = tl.minimum(tl.maximum(v, -clip_value), clip_value)
        tl.store(Out + 0 * N + off + idx, v, mask=mask)
        tl.store(Out + 1 * N + off + idx, v, mask=mask)
        tl.store(Out + 2 * N + off + idx, v, mask=mask)


@triton.jit
def _clip_stack_kernel_dim1(X, Out, M, K, clip_value, BLOCK: tl.constexpr):
    # stack_dimension == 1: output shape (M, 3, K), X shape (M, K)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = M * K
    for off in range(pid * BLOCK, total, nprog * BLOCK):
        idx = tl.arange(0, BLOCK)
        mask = idx < total
        m = (off + idx) // K
        k = (off + idx) % K
        v = tl.load(X + m * K + k, mask=mask)
        v = tl.minimum(tl.maximum(v, -clip_value), clip_value)
        base = m * (3 * K) + k
        tl.store(Out + base + 0 * K, v, mask=mask)
        tl.store(Out + base + 1 * K, v, mask=mask)
        tl.store(Out + base + 2 * K, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        total = M * K
        out_shape = list(x.shape)
        out_shape.insert(self.stack_dimension, 3)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK = 32
        grid = (256,)
        if self.stack_dimension == 0:
            _clip_stack_kernel_dim0[grid](x, out, total, self.clip_value, BLOCK=BLOCK)
        else:
            _clip_stack_kernel_dim1[grid](x, out, M, K, self.clip_value, BLOCK=BLOCK)
        return out
