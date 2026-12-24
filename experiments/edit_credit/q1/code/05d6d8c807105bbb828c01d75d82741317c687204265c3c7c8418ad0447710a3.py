import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(X, Out,
                        N, K,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))

    acc = 0.0
    for _ in tl.static_range(K):
        v = tl.max(x)
        acc += v
        # remove this occurrence so the next iteration picks the next-largest
        x = tl.where(x == v, float("-inf"), x)

    tl.store(Out + row, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super().__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        # x: (batch, width, height) contiguous; each row has N=input_size elems
        N = self.input_size
        K = self.k
        B = x.shape[0]
        x2 = x.reshape(B, N)
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _topk_nansum_kernel[(B,)](x2, out, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
