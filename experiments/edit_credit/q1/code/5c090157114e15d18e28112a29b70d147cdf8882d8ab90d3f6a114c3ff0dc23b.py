import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gemm_kernel(X, W, B, OUT, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                        GROUP_M: tl.constexpr, APPLY_RELU: tl.constexpr):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    # W is nn.Linear weight of shape (N, K): OUT[m, n] = sum_k X[m, k] * W[n, k] + B[n]
    # fp32 inputs and fp32 accumulation to match the reference exactly.
    x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = W + (offs_n[:, None] * K) + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        b = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bvec = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bvec[None, :]

    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)

    out_ptrs = OUT + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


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
        N1 = self.hidden_size
        N2 = self.num_classes
        dev = x.device

        x2 = x.to(torch.float32).contiguous()

        h = torch.empty((M, N1), dtype=torch.float32, device=dev)
        _linear_gemm_kernel[(triton.cdiv(M, 16) * triton.cdiv(N1, 16),)](
            x2, self.fc1.weight, self.fc1.bias, h, M, N1, K,
            BM=16, BN=16, BK=16, GROUP_M=8, APPLY_RELU=True, num_warps=4)

        # Elementwise chain (ReLU already applied in fc1) in fp32 to match reference.
        s = torch.softmax(h, dim=1)
        ht = torch.clamp(s, min=-1.0, max=1.0)

        out = torch.empty((M, N2), dtype=x.dtype, device=dev)
        _linear_gemm_kernel[(triton.cdiv(M, 16) * triton.cdiv(N2, 16),)](
            ht, self.fc2.weight, self.fc2.bias, out, M, N2, N1,
            BM=16, BN=16, BK=16, GROUP_M=8, APPLY_RELU=False, num_warps=4)
        return out
