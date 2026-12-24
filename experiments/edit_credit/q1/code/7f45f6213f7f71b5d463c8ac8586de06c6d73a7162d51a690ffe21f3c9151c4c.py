import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N + tl.arange(0, BLOCK_N))

    CHUNK: tl.constexpr = 32
    less = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for j_start in range(0, N, CHUNK):
        j_idx = j_start + tl.arange(0, CHUNK)
        x_j = tl.load(X + row * N + j_idx)  # (CHUNK,)
        x_i = tl.reshape(x, (BLOCK_N, 1))  # (BLOCK_N, 1)
        x_j_exp = tl.reshape(x_j, (1, CHUNK))  # (1, CHUNK)
        cmp = tl.where(x_i > x_j_exp, 1.0, 0.0)  # (BLOCK_N, CHUNK)
        less += tl.sum(cmp, axis=1)  # (BLOCK_N,)

    k = N // 2 - 1  # 63 for N=128
    mask = (less == k)
    val = tl.sum(tl.where(mask, x, 0.0))

    result = tl.math.tanh(val)
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _median_tanh_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
