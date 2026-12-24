import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out, N, clip_value, stack_dimension, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
    if stack_dimension == 0:
        # out shape (3, M, K): out[plane, m, k] = x[m, k]
        # total N = M*K, index n -> m = n // K, k = n % K
        # out index = plane * M * K + n
        tl.store(Out + 0 * N + offs, x, mask=mask)
        tl.store(Out + 1 * N + offs, x, mask=mask)
        tl.store(Out + 2 * N + offs, x, mask=mask)
    else:
        # stack_dimension == 1: out shape (M, 3, K)
        # need M and K; derive from N and K
        # We pass K via a scalar; but simpler: handle dim=1 by computing strides
        # out[m, plane, k] = x[m, k]
        # We'll handle this in a separate branch using M, K
        pass


@triton.jit
def _clip_stack_kernel_general(X, Out, M, K, clip_value, stack_dimension, BLOCK: tl.constexpr):
    # X is (M, K) row-major, N = M*K
    # stack_dimension 0 -> Out (3, M, K)
    # stack_dimension 1 -> Out (M, 3, K)
    # stack_dimension 2 -> Out (M, K, 3)
    N = M * K
    num_blocks = tl.cdiv(N, BLOCK)
    for block in range(0, num_blocks):
        offs = block * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
        m = offs // K
        k = offs % K
        if stack_dimension == 0:
            # Out (3, M, K): index = plane*M*K + m*K + k
            base = m * K + k
            tl.store(Out + 0 * N + base, x, mask=mask)
            tl.store(Out + 1 * N + base, x, mask=mask)
            tl.store(Out + 2 * N + base, x, mask=mask)
        elif stack_dimension == 1:
            # Out (M, 3, K): index = m*3*K + plane*K + k
            base = m * 3 * K + k
            tl.store(Out + base + 0 * K, x, mask=mask)
            tl.store(Out + base + 1 * K, x, mask=mask)
            tl.store(Out + base + 2 * K, x, mask=mask)
        else:
            # Out (M, K, 3): index = (m*K + k)*3 + plane
            base = (m * K + k) * 3
            tl.store(Out + base + 0, x, mask=mask)
            tl.store(Out + base + 1, x, mask=mask)
            tl.store(Out + base + 2, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        out_shape = list(x.shape)
        out_shape.insert(self.stack_dimension, 3)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (1,)
        _clip_stack_kernel_general[grid](
            x, out, M, K, self.clip_value, self.stack_dimension, BLOCK=BLOCK,
        )
        return out
