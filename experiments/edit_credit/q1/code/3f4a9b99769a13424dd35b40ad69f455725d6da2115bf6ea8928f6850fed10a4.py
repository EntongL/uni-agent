import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused Linear (y = x @ W^T + b) -> sigmoid -> ceil
# x: [M, K] row-major, W: [N, K] row-major (nn.Linear weight), b: [N]
# out[m, n] = ceil( sigmoid( sum_k x[m, k] * W[n, k] + b[n] ) )
@triton.jit
def _lin_sig_ceil_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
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

    # base pointers for this tile
    x_base = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K]; we need W[n, k] -> access w_ptr + offs_n * K + offs_k
    w_base = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - _k * BLOCK_K
        k_mask = offs_k < k_rem
        a = tl.load(x_base, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        bmat = tl.load(w_base, mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, bmat)
        x_base += BLOCK_K
        w_base += BLOCK_K * 1  # advance k for W: offs_k part increments by BLOCK_K

    # load bias [N]
    bvec = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bvec[None, :]

    # sigmoid in fp32 for stability then ceil
    af32 = acc.to(tl.float32)
    # sigmoid = 1 / (1 + exp(-x)); use stable branch to avoid overflow warnings
    pos = af32 >= 0
    # For x>=0: 1/(1+exp(-x)); for x<0: exp(x)/(1+exp(x))
    ex_neg = tl.exp(-af32)
    sig_pos = 1.0 / (1.0 + ex_neg)
    ex_pos = tl.exp(af32)
    sig_neg = ex_pos / (1.0 + ex_pos)
    sig = tl.where(pos, sig_pos, sig_neg)

    ce = tl.ceil(sig)
    out = ce.to(out_ptr.dtype.element_ty)

    out_base = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_base, out, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        weight = self.fc.weight  # [N, K]
        bias = self.fc.bias      # [N]
        x2d = x.contiguous()
        K = self._in_features
        N = self._out_features
        M = x2d.numel() // K

        out = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64

        # ensure multiples handled by masks; choose blocks dividing dims when possible
        def _next_pow2_multiple(v, cap_block):
            # choose a block size that is power of two >=1 and <= cap_block, use masking for remainder
            return cap_block

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _lin_sig_ceil_kernel[grid](
            x2d, weight, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        if x.dim() == 2:
            return out
        # restore original leading shape if any (reference uses 2D, keep general)
        return out.reshape(*x.shape[:-1], N)
