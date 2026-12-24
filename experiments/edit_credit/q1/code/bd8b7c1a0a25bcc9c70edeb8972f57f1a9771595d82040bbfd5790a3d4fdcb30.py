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
def _row_any_kernel(x2_ptr, anyout_ptr, N):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    mask = offs < N
    val = tl.load(x2_ptr + pid * N + offs, mask=mask, other=0.0)
    pos = (val > 0.0).to(tl.int8)
    r = tl.max(pos, 0)
    tl.store(anyout_ptr + pid, r)


@triton.jit
def _logical_and_kernel(x2_ptr, anyout_ptr, out_ptr, N):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    mask = offs < N
    base = pid * N + offs
    val = tl.load(x2_ptr + base, mask=mask, other=0.0)
    ay = tl.load(anyout_ptr + pid)
    res = (val > 0.0) & (ay > 0)
    tl.store(out_ptr + base, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.inp = input_size
        self.hid = hidden_size
        self.w1 = nn.Parameter(torch.empty(hidden_size, input_size, dtype=torch.float32))
        self.b1 = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.empty(hidden_size, hidden_size, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.w1, a=5 ** 0.5)
            nn.init.constant_(self.b1, 0.0)
            nn.init.kaiming_uniform_(self.w2, a=5 ** 0.5)
            nn.init.constant_(self.b2, 0.0)

    def forward(self, x):
        x = x.contiguous().float()
        M = x.shape[0]
        N = self.hid
        K = self.inp
        dev = x.device
        t1 = torch.empty((M, N), dtype=x.dtype, device=dev)
        t2 = torch.empty((M, N), dtype=x.dtype, device=dev)
        BM = min(64, max(16, triton.next_power_of_2(M)))
        BN = min(64, max(16, triton.next_power_of_2(N)))
        BK = min(64, max(16, triton.next_power_of_2(K)))
        _gemm_relu_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, self.w1, self.b1, t1, M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        _gemm_relu_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            t1, self.w2, self.b2, t2, M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        anyout = torch.empty((M,), dtype=torch.int8, device=dev)
        _row_any_kernel[(M,)](t2, anyout, N)
        out = torch.empty((M, N), dtype=torch.bool, device=dev)
        _logical_and_kernel[(M,)](t2, anyout, out, N)
        return out
