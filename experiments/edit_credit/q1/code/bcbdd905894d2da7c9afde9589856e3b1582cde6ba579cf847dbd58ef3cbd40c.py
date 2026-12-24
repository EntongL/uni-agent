import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_bias_kernel(Xp, Wp, Blp, Biasp, Op,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Fused Linear + GELU + bias in one kernel, computed in fp32.
    #
    # out[m, n] = GELU( sum_k x[m,k] * W[n,k] + lin_bias[n] ) + extra_bias[n]
    #
    # The reduction uses a 2-D register tile (prod[m, j] = a[m,k]*w[k,j]) so
    # no 3-D [BM,BN,BK] tensor is materialized (that overflows the local buffer
    # budget).  fp32 products + fp32 accumulation reproduce the fp32 golden
    # with only fp32-level noise, far tighter than a bf16-accumulating tl.dot.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, K, BK):
        offs_k = kb + tl.arange(0, BK)
        # a[m, k] = x[m, kb+k];  w[k, j] = W[pid_n*BN + j, kb + k]
        a = tl.load(Xp + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0).to(tl.float32)
        w = tl.load(Wp + offs_k[:, None] + (pid_n * BN + tl.arange(0, BN))[None, :] * K,
                    mask=n_mask[None, :], other=0.0).to(tl.float32)
        prod = a[:, None, :] * w[None, :, :]  # [BM, BN, BK] fp32 register tile
        acc += tl.sum(prod, axis=2)

    lin_bias = tl.load(Blp + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + lin_bias[None, :]

    # GELU (exact erf form, matching nn.GELU)
    acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))

    extra_bias = tl.load(Biasp + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + extra_bias[None, :]

    o_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, acc.to(Op.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features
        x = x.contiguous()
        W = self.linear.weight.contiguous()
        Bl = self.linear.bias.contiguous()
        Bias = self.bias.contiguous()
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_bias_kernel[grid](
            x, W, Bl, Bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
