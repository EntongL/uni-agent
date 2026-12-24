import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_sigmoid_ceil_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # x is (M, K); W is (N, K) so x @ W^T -> (M, N)
    a_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    # W row n is (K,), load W[rn, rk] transposed to (BK, BN)
    b_ptrs = w_ptr + rn[None, :] * K + rk[:, None]

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        cur_k = _k + rk
        mask_k = cur_k < K
        a_mask = mask_m[:, None] & mask_k[None, :]
        b_mask = mask_k[:, None] & mask_n[None, :]
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        bmat = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, bmat)
        a_ptrs += BK
        b_ptrs += BK

    # add bias (over N)
    bias_off = pid_n * BN + tl.arange(0, BN)
    bias_mask = bias_off < N
    bias = tl.load(b_ptr + bias_off, mask=bias_mask, other=0.0)
    acc = acc + bias[None, :]

    # sigmoid then ceil
    sg = tl.sigmoid(acc.to(tl.float32))
    res = tl.ceil(sg)

    out_off_n = bias_off
    out_ptrs = out_ptr + rm[:, None] * N + out_off_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        weight = self.fc.weight
        bias = self.fc.bias

        x2d = x.contiguous()
        M = x2d.shape[0]
        K = self._in_features
        N = self._out_features

        out = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)

        # dot requires dims >= 16; pad M tile up to at least 16
        BM = 16
        BN = 64
        BK = 64

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _lin_sigmoid_ceil_kernel[grid](
            x2d, weight, bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
