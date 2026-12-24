import torch
import torch.nn as nn
import triton
import triton.language as tl


# Vectorized (non-dot) GEMM tile: each program computes a (BM x BN) block of
# C = X @ W^T + b.  X is (M, K) row-major, W is (N, K) row-major, so
# C[m, n] = sum_k X[m, k] * W[n, k] + b[n].
# The K reduction is a scalar loop over K/BS tiles of shape (BM, BS) and
# (BN, BS), keeping per-thread register/uniform-buffer usage small.
@triton.jit
def _gemm_tile_kernel(
    X_ptr, W_ptr, B_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BS: tl.constexpr,
    do_relu: tl.constexpr,
    clamp_min: tl.constexpr,
    clamp_max: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_b = tl.arange(0, BS)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_base = X_ptr + offs_m[:, None] * K
    w_base = W_ptr + offs_n[:, None] * K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ks in range(0, K, BS):
        xk = tl.load(x_base + ks + offs_b[None, :],
                     mask=mask_m[:, None], other=0.0)
        wk = tl.load(w_base + ks + offs_b[None, :],
                     mask=mask_n[:, None], other=0.0)
        acc += tl.sum(xk[:, :, None] * wk[None, :, :], axis=1)

    b = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]

    if do_relu:
        acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(tl.maximum(acc, clamp_min), clamp_max)

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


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

        BM, BN, BS = 16, 16, 16

        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _gemm_tile_kernel[grid1](
            x, w1, b1, h,
            M, N1, K1,
            BM=BM, BN=BN, BS=BS,
            do_relu=True,
            clamp_min=self.clamp_min,
            clamp_max=self.clamp_max,
        )

        grid2 = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _gemm_tile_kernel[grid2](
            h, w2, b2, out,
            M, N2, K2,
            BM=BM, BN=BN, BS=BS,
            do_relu=False,
            clamp_min=self.clamp_min,
            clamp_max=self.clamp_max,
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
