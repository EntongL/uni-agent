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
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    # W row n is (K,), we need W[rn, rk]
    w_ptrs = w_ptr + rn[None, :] * K + rk[:, None]

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BM, BN), dtype=torch.float32)
    for _k in range(0, K, BK):
        cur_k = _k + rk
        mask_k = cur_k < K
        x_mask = mask_m[:, None] & mask_k[None, :]
        w_mask = mask_k[:, None] & mask_n[None, :]
        a = tl.load(x_ptrs, mask=x_mask, other=0.0)
        bmat = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(a, bmat)
        x_ptrs += BK
        w_ptrs += BK

    # add bias (over N)
    bias_mask = (pid_n * BN + tl.arange(0, BN)) < N
    bias = tl.load(b_ptr + pid_n * BN + tl.arange(0, BN), mask=bias_mask, other=0.0)
    acc = acc + bias[None, :]

    # sigmoid
    sg = tl.sigmoid(acc)
    # ceil
    res = tl.ceil(sg)

    out_ptrs = out_ptr + rm[:, None] * N + (pid_n * BN + tl.arange(0, BN))[None, :]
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

        BM = min(triton.next_power_of_2(M), 16)
        BM = max(BM, 16)
        BN = 64
        BK = 64

        # Ensure dot dims >= 16
        if BM < 16:
            BM = 16
        if BN < 16:
            BN = 16
        if BK < 16:
            BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _lin_sigmoid_ceil_kernel[grid](
            x2d, weight, bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
