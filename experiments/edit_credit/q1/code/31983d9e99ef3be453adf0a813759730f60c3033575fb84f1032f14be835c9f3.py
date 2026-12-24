import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                      M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        xk = tl.load(x_ptrs)
        wk = tl.load(w_ptrs)
        acc += tl.dot(xk, wk)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * N
    bias = tl.load(b_ptr + rn)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _row_any_kernel(x2_ptr, anyout_ptr, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    val = tl.load(x2_ptr + pid * N + offs)
    pos = (val > 0.0).to(tl.int8)
    r = tl.max(pos, 0)
    tl.store(anyout_ptr + pid, r)


@triton.jit
def _logical_and_kernel(x2_ptr, anyout_ptr, out_ptr, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    base = pid * N + offs
    val = tl.load(x2_ptr + base)
    ay = tl.load(anyout_ptr + pid)
    res = (val > 0.0) & (ay > 0)
    tl.store(out_ptr + base, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.inp = input_size
        self.hid = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous().float()
        M = x.shape[0]
        N = self.hid
        K = self.inp
        dev = x.device
        BM = min(64, max(16, triton.next_power_of_2(M)))
        BN = min(64, max(16, triton.next_power_of_2(N)))
        BK = min(64, max(16, triton.next_power_of_2(K)))
        x1 = torch.empty((M, N), dtype=torch.float32, device=dev)
        _gemm_relu_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, self.fc1.weight, self.fc1.bias, x1, M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        x2 = torch.empty((M, N), dtype=torch.float32, device=dev)
        _gemm_relu_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x1, self.fc2.weight, self.fc2.bias, x2, M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        anyout = torch.empty((M,), dtype=torch.int8, device=dev)
        _row_any_kernel[(M,)](x2, anyout, N)
        out = torch.empty((M, N), dtype=torch.bool, device=dev)
        _logical_and_kernel[(M,)](x2, anyout, out, N)
        return out
