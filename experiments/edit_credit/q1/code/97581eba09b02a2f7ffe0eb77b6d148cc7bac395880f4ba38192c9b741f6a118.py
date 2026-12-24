import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   x = Linear(in_features, out_features)(x)      # x @ W.T + b
#   x = F.log_softmax(x, dim=1)                   # log-softmax over out_features axis
#   x = torch.isnan(x)                            # boolean mask
#
# Layouts:
#   x_in : [M, K]   float32
#   W    : [N, K]   float32   (nn.Linear weight, out_features x in_features)
#   b    : [N]      float32
#   pre[i, n] = sum_k x_in[i, k] * W[n, k] + b[n]        # shape [M, N]
#   logsoftmax[i, n] = pre[i,n] - logsumexp_n(pre[i,:])
#   out[i, n] = isnan(logsoftmax[i, n])


@triton.jit
def _lin_logsoftmax_isnan_kernel(
    X_IN,          # *fp32 [M, K] row-major
    W,             # *fp32 [N, K] row-major
    BIAS,          # *fp32 [N]
    OUT,           # *i1  [M, N] row-major (bool)
    M, N, K,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN_FULL: tl.constexpr,   # full N (compile-time; N assumed to divide/equal tile)
    EVEN_K: tl.constexpr,
):
    row0 = tl.program_id(0) * BM          # first row handled by this program
    offs_m = row0 + tl.arange(0, BM)      # [BM]
    offs_n = tl.arange(0, BN_FULL)        # [BN_FULL] == full N axis
    offs_k = tl.arange(0, BK)             # [BK]

    # Masks for rows (M may not be multiple of BM). N axis handled fully in-tile.
    mask_m = offs_m < M

    acc = tl.zeros((BM, BN_FULL), dtype=tl.float32)

    k_step = BK if EVEN_K else triton.next_power_of_2(K)
    for k_start in range(0, K, BK):
        if EVEN_K:
            a_ptrs = X_IN + offs_m[:, None] * K + (k_start + offs_k)[None, :]
            w_ptrs = W + offs_n[None, :] * K + (k_start + offs_k)[:, None]
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            w = tl.load(w_ptrs)  # W[n, k] -> [BK, BN]
        else:
            kmask = (k_start + offs_k) < K
            a_ptrs = X_IN + offs_m[:, None] * K + (k_start + offs_k)[None, :]
            w_ptrs = W + offs_n[None, :] * K + (k_start + offs_k)[:, None]
            a = tl.load(a_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=kmask[:, None], other=0.0)
        # acc[ m, n ] += sum_k a[m, k] * W[n, k]
        acc += tl.dot(a, tl.trans(w))

    bias = tl.load(BIAS + offs_n)  # [N]
    pre = acc + bias[None, :]      # [BM, N]

    # log-softmax along N (axis 1) fully within tile
    mrow = tl.max(pre, axis=1)                 # [BM]
    mrow_safe = tl.where(tl.isinf(mrow), 0.0, mrow)
    # exp(pre - max); guard against nan/inf propagation matching torch semantics
    sh = tl.exp(pre - mrow_safe[:, None])      # [BM, N]
    lse = tl.log(tl.sum(sh, axis=1) + tl.finfo(tl.float32).tiny)  # [BM]
    logsm = pre - mrow_safe[:, None] - lse[:, None]  # == pre - logsumexp(pre)

    isn = tl.isnan(logsm)
    optrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optrs, isn, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.linear = nn.Linear(self.in_features, self.out_features)

    def forward(self, x):
        x_in = x
        dev = x_in.device
        M, K = x_in.shape
        N = self.out_features

        W = self.linear.weight            # [N, K]
        bias = self.linear.bias           # [N]

        x_f = x_in.contiguous()
        W_c = W.contiguous()
        bias_c = bias.contiguous() if bias is not None else torch.zeros(N, device=dev, dtype=x_f.dtype)

        out = torch.empty((M, N), device=dev, dtype=torch.bool)

        BM = 16
        BN_FULL = max(1, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))
        # Ensure tile K covers stride loop; BK must be power of two and <= K handled by EVEN_K.
        EVEN_K = (K % BK == 0)

        grid = (triton.cdiv(M, BM),)
        _lin_logsoftmax_isnan_kernel[grid](
            x_f, W_c, bias_c, out,
            M, N, K,
            BM=BM, BK=BK, BN_FULL=BN_FULL, EVEN_K=EVEN_K,
        )
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    Bf, InF, OutF = 64, 128, 64
    ref = Model(InF, OutF)
    cand = ModelNew(InF, OutF)
    with torch.no_grad():
        cand.linear.weight.copy_(ref.linear.weight)
        cand.linear.bias.copy_(ref.linear.bias)
    xi = torch.randn(Bf, InF)
    r = ref(xi)
    c = cand(xi)
    print("ref dtype/shape", r.dtype, tuple(r.shape))
    print("cand dtype/shape", c.dtype, tuple(c.shape))
    print("match torch.equal:", torch.equal(r, c))
