import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_exp_m1_kernel(ptr_lin, ptr_w, ptr_b, ptr_out,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """out[m,n] = expm1( silu( sum_k lin[m,k] * w[n,k] + b[n] ) )"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = ptr_lin + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = ptr_w + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(ptr_b + offs_n)
    z = acc + bias[None, :]
    silu = z * tl.sigmoid(z)
    y = tl.exp(silu) - 1.0

    out_ptrs = ptr_out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y.to(ptr_out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.weight.shape[0]
        x = x.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Block sizes: powers of two >= 16, bounded by problem dims.
        BM = torch.clamp(2 ** int(torch.ceil(torch.log2(torch.tensor(float(M))))), min=16, max=64).item()
        BN = torch.clamp(2 ** int(torch.ceil(torch.log2(torch.tensor(float(N))))), min=16, max=64).item()
        BK = torch.clamp(2 ** int(torch.ceil(torch.log2(torch.tensor(float(K))))), min=16, max=64).item()

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_exp_m1_kernel[grid](x, self.linear.weight, self.linear.bias, out,
                                 M, N, K, BM=BM, BN=BN, BK=BK)
        return out
