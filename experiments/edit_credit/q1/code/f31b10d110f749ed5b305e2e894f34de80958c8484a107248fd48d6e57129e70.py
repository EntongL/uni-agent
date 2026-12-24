import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(
    A_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, Y_ptr,
    M, N, N2,
    K1, K2,
    cmin, cmax,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # ---- first linear: h = x @ W1^T + b1, then ReLU ----
    a_ptrs = A_ptr + offs_m[:, None] * K1 + tl.arange(0, BK)[None, :]
    b1_ptrs = W1_ptr + tl.arange(0, BK)[:, None] * N + offs_n[None, :]
    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K1, BK):
        a = tl.load(a_ptrs)
        b1 = tl.load(b1_ptrs)
        acc1 += tl.dot(a, b1)
        a_ptrs += BK
        b1_ptrs += BK * N
    b1 = tl.load(B1_ptr + offs_n)
    acc1 = acc1 + b1[None, :]
    h = tl.maximum(acc1, 0.0)

    # ---- second linear: y = h @ W2^T + b2 ----
    offs_n2 = pid_n * BN + tl.arange(0, BN)
    a2_ptrs = Y_ptr + offs_m[:, None] * K2 + tl.arange(0, BK)[None, :]
    b2_ptrs = W2_ptr + tl.arange(0, BK)[:, None] * N2 + offs_n2[None, :]
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K2, BK):
        a2 = tl.load(a2_ptrs)
        b2 = tl.load(b2_ptrs)
        acc2 += tl.dot(a2, b2)
        a2_ptrs += BK
        b2_ptrs += BK * N2
    b2 = tl.load(B2_ptr + offs_n2)
    acc2 = acc2 + b2[None, :]

    # ---- clamp ----
    acc2 = tl.minimum(tl.maximum(acc2, cmin), cmax)

    c_ptrs = Y_ptr + offs_m[:, None] * N2 + offs_n2[None, :]
    tl.store(c_ptrs, acc2.to(Y_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        l1 = module_dict["linear1"]
        l2 = module_dict["linear2"]
        # raw buffers only (no nn submodules) to keep all compute in Triton
        self.register_buffer("w1", l1.weight.detach().clone())
        self.register_buffer("b1", l1.bias.detach().clone())
        self.register_buffer("w2", l2.weight.detach().clone())
        self.register_buffer("b2", l2.bias.detach().clone())
        self.clamp_min = float(clamp_min)
        self.clamp_max = float(clamp_max)

    def forward(self, x):
        x = x.contiguous()
        M, K1 = x.shape
        N = self.w1.shape[0]
        K2 = N
        N2 = self.w2.shape[0]

        y = torch.empty((M, N2), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _gemm_relu_kernel[grid](
            x, self.w1, self.b1, self.w2, self.b2, y,
            M, N, N2, K1, K2,
            self.clamp_min, self.clamp_max,
            BM=BM, BN=BN, BK=BK,
        )
        return y
