import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_gemm_kernel(
    Xp, Wp, Bp, Cp,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = Wp + offs_n[None, :] * K + offs_k[:, None]

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        a = tl.maximum(tl.minimum(a, 1.0), 0.0)
        b = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK * K

    c_ptrs = Cp + offs_m[:, None] * N + offs_n[None, :]
    bvals = tl.load(Bp + offs_n, mask=n_mask, other=0.0)
    acc = acc + bvals[None, :]

    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Replicate nn.Linear weight/bias init (kaiming_uniform, a=sqrt(5)).
        fan_in = in_features
        std = 1.0 / (fan_in ** 0.5)
        bound = (6.0 / fan_in) ** 0.5
        weight = torch.empty((out_features, in_features), dtype=torch.float32)
        nn.init.uniform_(weight, -bound, bound)
        bias = torch.empty((out_features,), dtype=torch.float32)
        nn.init.uniform_(bias, -bound, bound)
        self.register_parameter("weight", nn.Parameter(weight))
        self.register_parameter("bias", nn.Parameter(bias))

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = min(triton.next_power_of_2(M), 128)
        BN = min(triton.next_power_of_2(N), 128)
        BK = min(triton.next_power_of_2(K), 32)
        if K >= 64:
            BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_gemm_kernel[grid](
            x, self.weight, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
