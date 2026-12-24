import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_ceil_kernel(
    x_ptr,          # (M, K) fp32, row-major
    w_ptr,          # (N, K) fp32 weight of nn.Linear, row-major (out, in)
    b_ptr,          # (N,) fp32 bias
    out_ptr,        # (M, N) fp32
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # x tile pointer base: x[offs_m, 0]
    x_base = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # w tile: w is (N, K); we need w[offs_n, offs_k] -> (BLOCK_N, BLOCK_K), then transpose for dot
    w_base = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = offs_k < K
        a_mask = m_mask[:, None] & k_mask[None, :]
        b_mask = n_mask[:, None] & k_mask[None, :]
        a = tl.load(x_base, mask=a_mask, other=0.0)            # (BLOCK_M, BLOCK_K)
        b = tl.load(w_base, mask=b_mask, other=0.0)            # (BLOCK_N, BLOCK_K)
        # acc += a @ b^T
        acc += tl.dot(a, tl.trans(b))
        x_base += BLOCK_K
        w_base += BLOCK_K

    # add bias
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)     # (BLOCK_N,)
    acc = acc + bias[None, :]

    # sigmoid: 1 / (1 + exp(-x))
    neg_exp = tl.exp(-acc)
    sig = 1.0 / (1.0 + neg_exp)

    # ceil
    res = tl.ceil(sig)

    out_base = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_base, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        weight = self.fc.weight            # (N, K)
        bias = self.fc.bias                # (N,)

        M, K = x.shape
        N = weight.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Fixed safe tiling for this Linear+sigmoid+ceil operator (batch=16, in=1024, out=512).
        # tl.dot requires each operand dim >= 16; keep M-block a power-of-two at least 16, <= 128.
        mp2 = triton.next_power_of_2(M)
        BM = mp2
        if BM < 16:
            BM = 16
        if BM > 128:
            BM = 128
        BN = 64
        BK = 64

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_sigmoid_ceil_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out
