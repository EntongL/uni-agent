import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)

    # grouped ordering for better L2 reuse
    group_size = GROUP_M * num_pid_n
    group_id = pid_m // group_size
    first_pid_m = group_id * GROUP_M
    group_m_size = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid_m - first_pid_m) % group_m_size)
    pid_n = (pid_m - first_pid_m) // group_m_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K); element (n, k) at W_ptr + n*K + k
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        # fuse the (idempotent) hardtanh clamp into the GEMM input
        x = tl.clamp(x, 0.0, 1.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK

    b_ptrs = B_ptr + offs_n
    b = tl.load(b_ptrs, mask=mask_n, other=0.0)
    acc = acc + b[None, :]

    y_ptrs = Y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        torch.manual_seed(0)
        self.register_buffer(
            "weight", torch.randn(out_features, in_features, dtype=torch.float32)
        )
        self.register_buffer(
            "bias", torch.zeros(out_features, dtype=torch.float32)
        )

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_linear_kernel[grid](
            x, self.weight, self.bias, y,
            M, N, K,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )
        return y
