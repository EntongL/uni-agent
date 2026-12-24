import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X, Out,
                    n_rows, K,
                    BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * K
    acc = tl.zeros((BLOCK_K,), dtype=X.dtype.element_ty)
    for start in tl.range(0, K, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        mask = offs < K
        vals = tl.load(base + offs, mask=mask)
        acc += vals
    res = tl.sum(acc, axis=0)
    tl.store(Out + row, res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x_2d = x.view(x.size(0), -1)
        n_rows = x_2d.size(0)
        K = x_2d.size(1)
        out = torch.empty((n_rows,), device=x.device, dtype=x.dtype)
        BLOCK_K = triton.next_power_of_2(K)
        # cap block size to avoid huge registers
        BLOCK_K = min(BLOCK_K, 1024)
        _row_sum_kernel[(n_rows,)](x_2d, out, n_rows, K, BLOCK_K=BLOCK_K)
        return out
