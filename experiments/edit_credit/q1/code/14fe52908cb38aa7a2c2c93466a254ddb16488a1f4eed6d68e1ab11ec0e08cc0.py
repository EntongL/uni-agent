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
        a = tl.maximum(tl.minimum(a, 1.0), 0.0)  # hardtanh(x, 0, 1)
        b = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK * K

    bvals = tl.load(Bp + offs_n, mask=n_mask, other=0.0)
    acc = acc + bvals[None, :]

    c_ptrs = Cp + offs_m[:, None] * N + offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_parameter(
            "weight", nn.Parameter(torch.eye(in_features, out_features, dtype=torch.float32)))
        self.register_parameter(
            "bias", nn.Parameter(torch.zeros(out_features, dtype=torch.float32)))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        W = self.weight  # (N, K)
        bias = self.bias  # (N,)
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = min(triton.next_power_of_2(M), 128)
        BN = min(triton.next_power_of_2(N), 128)
        BK = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_gemm_kernel[grid](
            x, W, bias, out, M, N, K, BM=BM, BN=BN, BK=BK,
        )
        return out
