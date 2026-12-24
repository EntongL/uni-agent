import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out, M, N, clip_value, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    row = pid // num_n
    col = (pid % num_n) * BLOCK_N
    rm = row * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = col + tl.arange(0, BLOCK_N)
    mask = (rm < M) & (rn < N)
    v = tl.load(X + rm * N + rn, mask=mask, other=0)
    v = tl.minimum(tl.maximum(v, -clip_value), clip_value)
    base = rm * (3 * N) + rn
    tl.store(Out + base, v, mask=mask)
    tl.store(Out + base + N, v, mask=mask)
    tl.store(Out + base + 2 * N, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        out_shape = list(shape)
        out_shape[self.stack_dimension] = 3
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        m = out.shape[0]
        n = out.shape[1]
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(m, BLOCK_M) * triton.cdiv(n, BLOCK_N),)
        _clip_stack_kernel[grid](x, out, m, n, self.clip_value,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
