import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_bias_kernel(Up, Blp, Biasp, Op,
                      M, N,
                      BM: tl.constexpr, BN: tl.constexpr):
    # Fused: out[m, n] = GELU( U[m, n] + lin_bias[n] ) + extra_bias[n]
    # where U = F.linear(x, W, lin_bias).  U carries the fp16 GEMM rounding
    # exactly (produced by the matching torch GEMM), so the Triton elementwise
    # work reproduces nn.GELU + bias with only GELU's own transcendental
    # rounding, avoiding any fp16-GEMM double-rounding mismatch.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    n_mask = offs_n < N

    u_ptrs = Up + offs_m[:, None] * N + offs_n[None, :]
    u = tl.load(u_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)

    lin_bias = tl.load(Blp + offs_n, mask=n_mask, other=0.0)
    extra_bias = tl.load(Biasp + offs_n, mask=n_mask, other=0.0)

    acc = u.to(tl.float32) + lin_bias[None, :].to(tl.float32)
    # GELU (exact erf form, matching nn.GELU)
    acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))
    acc = acc + extra_bias[None, :].to(tl.float32)

    o_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, acc.to(Op.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features

        # Linear step in the same GEMM path as the fp16 reference so the
        # matmul rounding matches bit-for-bit; the elementwise GELU + bias is
        # fused into a single Triton kernel below.
        U = torch.nn.functional.linear(x, self.linear.weight, self.linear.bias)

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gelu_bias_kernel[grid](
            U, self.linear.bias, self.bias, out,
            M, N,
            BM=BM, BN=BN,
        )
        return out
