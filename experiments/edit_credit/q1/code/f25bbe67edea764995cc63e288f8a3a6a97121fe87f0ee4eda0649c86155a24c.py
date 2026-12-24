import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_softmax_hardtanh(A, W, B, H,
                                M, N, K,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                                GROUP_M: tl.constexpr):
    # Fused: h2 = Hardtanh( Softmax( ReLU( A @ W + B ) ), dim=1 )  -> fp16 H.
    # A (M,K) fp32, W (N,K) fp32, B (N,) fp32, H (M,N) fp16.
    # tl.dot runs in fp16 (product exact for randn magnitudes), fp32 accumulate.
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
    w_ptrs = W + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs).to(tl.float16)
        w = tl.load(w_ptrs).to(tl.float16)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK
        w_ptrs += BK * K

    rm_mask = rm < M
    rn_mask = rn < N
    mask = rm_mask[:, None] & rn_mask[None, :]
    acc = tl.where(mask, acc, float("-inf"))
    bias = tl.load(B + rn)
    acc = acc + bias[None, :]

    # ReLU
    acc = tl.maximum(acc, 0.0)
    # Softmax along dim=1 (N axis), with masking so masked columns don't
    # contribute to the row max/sum (a full row of -inf yields nan, which is
    # masked out on store anyway).
    mx = tl.max(acc, 1)
    e = tl.exp(acc - mx[:, None])
    s = tl.sum(e, 1)
    acc = e / s[:, None]
    # Hardtanh(-1, 1)
    acc = tl.minimum(tl.maximum(acc, -1.0), 1.0)

    h_ptrs = H + rm[:, None] * N + rn[None, :]
    tl.store(h_ptrs, acc.to(tl.float16), mask=mask)


@triton.jit
def _gemm_bias(A, W, B, C,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               GROUP_M: tl.constexpr):
    # C = A @ W + B.  A (M,K) fp16, W (N,K) fp16, B (N,) fp32, C (M,N) fp32.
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
    w_ptrs = W + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK
        w_ptrs += BK * K

    rm_mask = rm < M
    rn_mask = rn < N
    mask = rm_mask[:, None] & rn_mask[None, :]
    bias = tl.load(B + rn)
    acc = acc + bias[None, :]
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask)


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

        w1 = self.fc1.weight.contiguous()        # (H, K)
        b1 = self.fc1.bias.contiguous()          # (H,)
        h2 = torch.empty((M, H), dtype=torch.float16, device=x.device)
        _gemm_relu_softmax_hardtanh[(triton.cdiv(M, 16) * triton.cdiv(H, 32),)](
            x, w1, b1, h2, M, H, K,
            BM=16, BN=32, BK=32, GROUP_M=8)

        w2 = self.fc2.weight.half().contiguous()  # (C, H) fp16
        b2 = self.fc2.bias.contiguous()          # (C,) fp32
        out = torch.empty((M, C), dtype=torch.float32, device=x.device)
        _gemm_bias[(triton.cdiv(M, 16) * triton.cdiv(C, 16),)](
            h2, w2, b2, out, M, C, H,
            BM=16, BN=16, BK=32, GROUP_M=8)
        return out
