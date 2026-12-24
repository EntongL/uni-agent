import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out, M, K, clip_value, stack_dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = M * K
    for off in range(pid * BLOCK, total, nprog * BLOCK):
        idx = tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(X + off + idx, mask=mask)
        v = tl.minimum(tl.maximum(v, -clip_value), clip_value)
        if stack_dim == 0:
            # output shape (3, M, K): Out[p, m, k] at p*M*K + m*K + k
            tl.store(Out + 0 * total + off + idx, v, mask=mask)
            tl.store(Out + 1 * total + off + idx, v, mask=mask)
            tl.store(Out + 2 * total + off + idx, v, mask=mask)
        else:
            # output shape (M, 3, K): Out[m, s, k] at m*3*K + s*K + k
            m = (off + idx) // K
            k = (off + idx) % K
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
        M, K = x.shape
        total = M * K
        out_shape = list(x.shape)
        out_shape.insert(self.stack_dimension, 3)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK = 32
        grid = (256,)
        _clip_stack_kernel[grid](x, out, M, K, self.clip_value, self.stack_dimension, BLOCK=BLOCK)
        return out
