import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_argmax_kernel(X, W, Bias, Out, M, N, K,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM
    row_off = rows + tl.arange(0, BM)
    row_mask = row_off < M

    # accumulate dot product: out[m, n] = sum_k x[m, k] * w[n, k] + bias[n]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + tl.arange(0, BK)
        k_mask = k_off < K
        x = tl.load(X + row_off[:, None] * K + k_off[None, :],
                    mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(W + (k0 + tl.arange(0, BK))[None, :] * N + tl.arange(0, BN)[:, None],
                    mask=k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    n_off = tl.arange(0, BN)
    bias = tl.load(Bias + n_off)
    acc += bias[None, :]

    # argmax over dim=1 (N) for each row
    max_val = tl.max(acc, axis=1)
    # index of first max
    eq = (acc == max_val[:, None])
    # pick smallest column index where eq is true
    idx = tl.where(eq, tl.arange(0, BN)[None, :], BN)
    result = tl.min(idx, axis=1)

    tl.store(Out + row_off, result.to(Out.dtype.element_ty), mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer('weight', torch.empty(out_features, in_features))
        self.register_buffer('bias', torch.empty(out_features))

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.int64)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        BM = 16
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM),)
        _linear_argmax_kernel[grid](
            x, self.weight, self.bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
