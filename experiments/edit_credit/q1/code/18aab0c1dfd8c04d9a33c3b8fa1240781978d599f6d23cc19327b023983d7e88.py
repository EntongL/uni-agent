import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, N, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N

    NEG_INF = float("-inf")
    NEG_NAN = float("-nan")

    # running k-th largest finite value
    kth = NEG_INF
    # running sum of the K largest finite values
    acc = tl.zeros((), dtype=tl.float32)

    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        v = tl.load(base + offs, mask=mask, other=NEG_INF)

        # NaN-aware compare: a NaN never compares greater than a finite kth
        greater = v > kth

        # promote kth down to the k-th largest value
        kth_new = tl.maximum(kth, v)
        for _ in tl.static_range(K - 1):
            kth_new = tl.minimum(kth_new, tl.where(greater, NEG_NAN, v))
            greater = v > kth_new
        kth = kth_new

        # accumulate the K largest values (finite only; NaNs excluded by >)
        for _ in tl.static_range(K):
            sel = tl.sum(tl.where(greater, 1.0, 0.0))
            if sel > 0:
                acc += tl.sum(tl.where(greater, v, 0.0))
            greater = tl.where(greater, False, v > kth)

    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super().__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        batch_size = x.shape[0]
        N = x.shape[1]
        K = self.k

        out = torch.empty(batch_size, dtype=torch.float32, device=x.device)

        # fixed power-of-two block; N (16384) is always a multiple of this
        BLOCK_SIZE = 1024
        _topk_nansum_kernel[(batch_size,)](x, out, N, K, BLOCK_SIZE=BLOCK_SIZE)

        return out
