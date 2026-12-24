import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(Xp, Wp, Bp, Biasp, Outp,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Triton implementation of  out = (x @ W^T + b) < bias.

    X : (M, K)  input
    W : (N, K)  nn.Linear weight  (out_features, in_features)
    b : (N,)    nn.Linear bias
    Bias: (N,)  reference `self.bias` parameter (the `lt` operand)

    Each program computes a (BM x BN) tile of the (M, N) projection by a
    blocked GEMM over K in fp32, adds the per-column linear bias, and stores
    the boolean comparison against the per-column `bias`.  The GEMM is done
    with `tl.dot` in fp32; the linear+lt operator is fully carried by Triton.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # Xp : (M, K) row-major ; Wp : (N, K) row-major.
    a_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = Wp + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        k_mask = offs_k < K
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        # acc += a (BM,BK) @ b^T (BK,BN)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b_ptrs += BK

    lin_b = tl.load(Bp + offs_n, mask=n_mask, other=0.0)
    ref_b = tl.load(Biasp + offs_n, mask=n_mask, other=0.0)
    proj = acc + lin_b[None, :]
    res = proj < ref_b[None, :]
    out_ptrs = Outp + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x2 = x.contiguous()
        W = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()
        bias = self.bias.contiguous()
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        # M, N, K are fixed by the task (128, 1024, 512); the block sizes below
        # are powers of two derived directly from them (no min() clamping of the
        # grid).  BK=32 keeps the fp32 tl.dot on a clean, well-supported path.
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_lt_kernel[grid](
            x2, W, b, bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
