import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_sigmoid_ceil_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W has shape (N, K); compute sum_k x[m,k]*W[n,k]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in tl.range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        bmat = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, bmat)
        x_ptrs += BK
        w_ptrs += BK

    bvals = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bvals[None, :]

    sig = tl.sigmoid(acc)
    ce = tl.ceil(sig)

    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, ce.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        weight = self.fc.weight  # (N, K)
        bias = self.fc.bias      # (N,)
        K = self._in_features
        N = self._out_features
        M = x.shape[0]
        x2 = x.contiguous()

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # fixed block selection without min()/max() builtins
        nM = triton.next_power_of_2(M)
        if nM < 16:
            BM = 16
        elif nM > 128:
            BM = 128
        else:
            BM = nM

        nK = triton.next_power_of_2(K)
        if nK < 16:
            BK = 16
        elif nK > 128:
            BK = 128
        else:
            BK = nK

        BN = 64

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _lin_sigmoid_ceil_kernel[grid](
            x2, weight, bias, y,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y
