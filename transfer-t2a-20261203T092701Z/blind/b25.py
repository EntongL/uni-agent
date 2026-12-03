import torch
import triton
import triton.language as tl


@triton.jit
def gemm_residual_fp16(
    a_ptr, b_ptr, res_ptr, y_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn,
    stride_rm, stride_rn, stride_ym, stride_yn,
    num_k,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for step in range(num_k):
        k_left = K - step * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Load residual in FP32
    res_ptrs = res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :] * stride_rn
    res = tl.load(res_ptrs, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0).to(tl.float32)

    # Add residual in FP32
    acc = acc + res

    # Store as FP16
    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.BLOCK_M = 128
        self.BLOCK_N = 128
        self.BLOCK_K = 64

    def forward(self, a, b, residual):
        M, K = a.shape
        N = b.shape[1]

        y = torch.empty((M, N), dtype=torch.float16, device=a.device)

        grid = (triton.cdiv(M, self.BLOCK_M) * triton.cdiv(N, self.BLOCK_N),)

        gemm_residual_fp16[grid](
            a, b, residual, y,
            M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            residual.stride(0), residual.stride(1),
            y.stride(0), y.stride(1),
            triton.cdiv(K, self.BLOCK_K),
            BLOCK_M=self.BLOCK_M,
            BLOCK_N=self.BLOCK_N,
            BLOCK_K=self.BLOCK_K,
        )

        return y