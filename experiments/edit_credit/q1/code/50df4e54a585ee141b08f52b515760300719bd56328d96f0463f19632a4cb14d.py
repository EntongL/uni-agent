import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(A, B, C,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 GROUP_M: tl.constexpr):
    # C = A @ B where A is (M,K), B is (N,K) row-major -> C[m,n] = sum_k A[m,k]*B[n,k]
    # Emulates CANN fp32 Linear: fp32 accumulate over fp16 tensor-core dot products.
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs).to(tl.float16)
        b = tl.load(b_ptrs).to(tl.float16)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * K

    rm_mask = rm < M
    rn_mask = rn < N
    mask = rm_mask[:, None] & rn_mask[None, :]
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask)


@triton.jit
def _act_kernel(X, M, N,
                BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // N
    col = pid % N
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask).to(tl.float32)
    x = tl.maximum(x, 0.0)
    mx = tl.max(x, 0)
    e = tl.exp(x - mx)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    y = e / s
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)
    tl.store(X + row * N + offs, y.to(X.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        C = self.num_classes
        x = x.contiguous()

        a1 = self.fc1.weight.t().contiguous()   # (K, H)
        b1 = self.fc1.bias.contiguous()         # (H,)
        h = torch.empty((M, H), dtype=x.dtype, device=x.device)
        _gemm_kernel[(triton.cdiv(M, 32) * triton.cdiv(H, 32),)](
            x, a1, h, M, H, K, BM=32, BN=32, BK=32, GROUP_M=8)
        h += b1

        act = h
        _act_kernel[(M * H,)](act, M, H, BLOCK=triton.next_power_of_2(H))

        a2 = self.fc2.weight.t().contiguous()   # (H, C)
        b2 = self.fc2.bias.contiguous()         # (C,)
        out = torch.empty((M, C), dtype=x.dtype, device=x.device)
        _gemm_kernel[(triton.cdiv(M, 32) * triton.cdiv(C, 32),)](
            act, a2, out, M, C, H, BM=32, BN=32, BK=32, GROUP_M=8)
        out += b2
        return out
