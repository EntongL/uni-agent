import torch
import torch.nn as nn
import torch.nn.init as init
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_sigmoid_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * K + tl.arange(0, BK)[None, :]
    w_ptrs = W_ptr + offs_n[:, None] * K + tl.arange(0, BK)[None, :]

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    # double sigmoid
    acc = tl.sigmoid(acc)
    acc = tl.sigmoid(acc)

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # weight is [out_features, in_features], bias is [out_features]
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        # Replicate torch.nn.Linear default initialization (kaiming_uniform_ for
        # weight with a=math.sqrt(5), uniform_ for bias) so that parameter
        # distributions match the reference model.
        init.kaiming_uniform_(self.weight, a=5.0 ** 0.5)
        fan_in = self.in_features
        bound = 1.0 / (fan_in ** 0.5)
        init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_sigmoid_sigmoid_kernel[grid](
            x, self.weight, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
