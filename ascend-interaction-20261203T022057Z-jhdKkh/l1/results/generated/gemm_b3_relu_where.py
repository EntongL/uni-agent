import triton
import triton.language as tl

@triton.jit
def stage_gemm_dot(a, b, acc):
    return tl.dot(a, b, acc)
@triton.jit
def stage_bias(acc, bias):
    return acc + bias
@triton.jit
def stage_relu_where(acc):
    return tl.where(acc > 0, acc, 0.0)
@triton.jit
def stage_cast_store(acc, y_ptr, offs_m, offs_n, stride_ym, stride_yn, M, N):
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, acc.to(tl.float16), mask=mask)

@triton.jit
def gemm_epilogue_composed(
    a_ptr, b_ptr, bias_ptr, y_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_ym, stride_yn,
    num_k, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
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
        acc = stage_gemm_dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc = stage_bias(acc, bias[None, :])
    acc = stage_relu_where(acc)
    stage_cast_store(acc, y_ptr, offs_m, offs_n, stride_ym, stride_yn, M, N)
