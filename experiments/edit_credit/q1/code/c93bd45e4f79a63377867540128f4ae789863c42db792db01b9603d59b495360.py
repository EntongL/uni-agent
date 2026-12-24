import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_sigmoid_ceil_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m = pid_m
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_row = x_ptr + m * K
    w_base = w_ptr + offs_n[:, None] * K
    mask_n = offs_n < N

    acc = tl.zeros((BN,), dtype=tl.float32)
    for kt in tl.range(0, tl.cdiv(K, BK)):
        koff = offs_k + kt * BK
        mask_k = koff < K
        xv = tl.load(x_row + koff, mask=mask_k, other=0.0)  # (BK,)
        wtile = tl.load(w_base + koff[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0)  # (BN, BK)
        acc += tl.sum(wtile * xv[None, :], 1)

    bvals = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bvals

    sig = tl.sigmoid(acc)
    ce = tl.ceil(sig)

    y_ptrs = y_ptr + m * N + offs_n
    tl.store(y_ptrs, ce.to(y_ptr.dtype.element_ty), mask=mask_n)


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
        w2 = weight.contiguous()

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BN = 32
        BK = 128
        if BK > K:
            BK = triton.next_power_of_2(K)

        grid = (M, triton.cdiv(N, BN))
        _lin_sigmoid_ceil_kernel[grid](
            x2, w2, bias, y,
            M, N, K,
            BN=BN, BK=BK,
        )
        return y
