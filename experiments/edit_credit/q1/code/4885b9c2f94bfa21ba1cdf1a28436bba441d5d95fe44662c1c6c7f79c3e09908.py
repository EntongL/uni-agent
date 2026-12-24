import torch
import torch.nn as nn
import triton
import triton.language as tl


# GEMM tile (row-major / K-major tl.dot): C = X @ W^T + b, then optional ReLU
# and clamp to [min, max].
#   X : (M, K) row-major   (activations)
#   W : (N, K) row-major   (nn.Linear weight, stored as out x in)
#   b : (N,)
#   C[m, n] = sum_k X[m, k] * W[n, k] + b[n]
# We load x as (BK, BM) and w as (BK, BN) directly (no tl.trans), so the
# tl.dot reduces over the K axis. ReLU/clamp run in fp32 before casting.
@triton.jit
def _gemm_relu_clamp_kernel(
    X_ptr, W_ptr, B_ptr, C_ptr,
    M, N, K,
    clamp_min, clamp_max,
    do_relu: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # x tile: (BK, BM) -> x[k, m] = X[m, k]
    x_ptrs = X_ptr + offs_m[None, :] * K + offs_k[:, None]
    # w tile: (BK, BN) -> w[k, n] = W[n, k]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        xk = tl.load(x_ptrs, mask=mask_m[None, :], other=0.0)
        wk = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(xk, wk, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + b[None, :]

    if do_relu:
        acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(tl.maximum(acc, clamp_min), clamp_max)

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.in_features = in_features
        self.out_features = out_features
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = x.contiguous()
        dtype = x.dtype
        lin1 = self.module_dict["linear1"]
        lin2 = self.module_dict["linear2"]
        w1 = lin1.weight.contiguous()  # (out_features, in_features)
        b1 = lin1.bias.contiguous()
        w2 = lin2.weight.contiguous()  # (in_features, out_features)
        b2 = lin2.bias.contiguous()

        M = x.shape[0]
        K1 = x.shape[1]   # in_features
        N1 = w1.shape[0]  # out_features
        K2 = w2.shape[1]  # out_features
        N2 = w2.shape[0]  # in_features

        h = torch.empty((M, N1), device=x.device, dtype=dtype)
        out = torch.empty((M, N2), device=x.device, dtype=dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32

        grid1 = (triton.cdiv(M, BLOCK_M), triton.cdiv(N1, BLOCK_N))
        _gemm_relu_clamp_kernel[grid1](
            x, w1, b1, h,
            M, N1, K1,
            self.clamp_min, self.clamp_max,
            do_relu=True,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        grid2 = (triton.cdiv(M, BLOCK_M), triton.cdiv(N2, BLOCK_N))
        _gemm_relu_clamp_kernel[grid2](
            h, w2, b2, out,
            M, N2, K2,
            self.clamp_min, self.clamp_max,
            do_relu=False,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    in_features = 128
    out_features = 256
    batch_size = 128
    clamp_min = 0.0
    clamp_max = 1.0
    module_dict = {
        "linear1": nn.Linear(in_features, out_features),
        "relu": nn.ReLU(),
        "linear2": nn.Linear(out_features, in_features),
    }
    ref = torch.nn.Sequential(module_dict["linear1"], module_dict["relu"], module_dict["linear2"])
    x = torch.randn(batch_size, in_features)
    ref_out = torch.clamp(ref(x), min=clamp_min, max=clamp_max)
    cand = ModelNew(in_features, out_features, clamp_min, clamp_max, module_dict)
    out = cand(x)
    print("max abs diff:", (ref_out - out).abs().max().item())
