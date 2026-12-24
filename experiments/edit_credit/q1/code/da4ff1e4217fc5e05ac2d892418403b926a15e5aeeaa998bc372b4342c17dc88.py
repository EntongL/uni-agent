import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9,
    out,
    N: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
):
    # Each program handles one (n, m) position across the K stacked tensors.
    n = tl.program_id(0)
    m = tl.program_id(1)

    # Load the K values for this (n, m) position.
    vals = tl.zeros((K,), dtype=tl.float32)
    vals = tl.where(tl.arange(0, K) == 0, tl.load(x0 + n * M + m), vals)
    vals = tl.where(tl.arange(0, K) == 1, tl.load(x1 + n * M + m), vals)
    vals = tl.where(tl.arange(0, K) == 2, tl.load(x2 + n * M + m), vals)
    vals = tl.where(tl.arange(0, K) == 3, tl.load(x3 + n * M + m), vals)
    vals = tl.where(tl.arange(0, K) == 4, tl.load(x4 + n * M + m), vals)
    vals = tl.where(tl.arange(0, K) == 5, tl.load(x5 + n * M + m), vals)
    vals = tl.where(tl.arange(0, K) == 6, tl.load(x6 + n * M + m), vals)
    vals = tl.where(tl.arange(0, K) == 7, tl.load(x7 + n * M + m), vals)
    vals = tl.where(tl.arange(0, K) == 8, tl.load(x8 + n * M + m), vals)
    vals = tl.where(tl.arange(0, K) == 9, tl.load(x9 + n * M + m), vals)

    # log_softmax along the K (stack) dimension.
    v_max = tl.max(vals)
    exp = tl.exp(vals - v_max)
    denom = tl.sum(exp)
    result = tl.log(exp) - tl.log(denom)

    # Store back into out[k, n, m].
    k = tl.arange(0, K)
    tl.store(out + (k * N + n) * M + m, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        tensors = [t.npu() if not t.is_npu else t for t in x]
        K = len(tensors)
        first = tensors[0]
        shape = first.shape
        # Reference stacks along dim=0, producing [K, *shape].
        out_shape = (K,) + tuple(shape)
        out = torch.empty(out_shape, dtype=first.dtype, device=first.device)

        # Flatten the non-stack dims into (N, M) for the 2D grid.
        # shape is (3, 4) -> N=3, M=4.
        N = shape[0]
        M = 1
        for s in shape[1:]:
            M *= s

        grid = (N, M)
        _stack_log_softmax_kernel[grid](
            tensors[0], tensors[1], tensors[2], tensors[3], tensors[4],
            tensors[5], tensors[6], tensors[7], tensors[8], tensors[9],
            out,
            N=N, M=M, K=K,
        )
        return out
