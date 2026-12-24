import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # y[m,n] = round( sum_k x[m,k]*W[n,k] + bias[n] )
    # x:(M,K)  W:(N,K)  bias:(N,)  out:(M,N)
    # Use tl.dot with A=(BM,BK)=x tile, Bt=(BK,BN)=W^T tile.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    # A[m,k] = x[m,k]
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    a_mask = mask_m[:, None] & mask_k[None, :]
    a = tl.load(a_ptrs, mask=a_mask, other=0.0)

    # Wt[k,n] = W[n,k]
    wt_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]
    wt_mask = mask_n[None, :] & mask_k[:, None]
    wt = tl.load(wt_ptrs, mask=wt_mask, other=0.0)

    acc = tl.dot(a, wt)  # (BM, BN)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    # torch.round = round-half-to-even
    fl = tl.floor(acc)
    frac = acc - fl
    base = tl.floor(acc + 0.5)
    tie = (frac == 0.5)
    fl_even = ((fl.to(tl.int32) & 1) == 0)
    acc = tl.where(tie, tl.where(fl_even, fl, fl + 1.0), base)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.linear.weight  # (N, K)
        bias = self.bias             # (N,)
        M, K = x.shape
        N = self.out_features

        x2 = x.contiguous()
        w2 = weight.contiguous()
        b2 = bias.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # pad block sizes to >=16 for tl.dot
        BM = max(16, triton.next_power_of_2(M))
        BN = max(16, triton.next_power_of_2(N))
        BK = max(16, triton.next_power_of_2(K))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_round_kernel[grid](
            x2, w2, b2, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
