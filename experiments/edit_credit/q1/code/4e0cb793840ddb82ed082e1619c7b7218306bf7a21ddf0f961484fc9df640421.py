import torch
import torch.nn as nn
import triton
import triton.language as tl


# fp64 matmul: C[m,n] = sum_k A[m,k]*B[n,k]  (A:(M,K), B:(N,K), C:(M,N))
# One program per output element; scalar fp64 accumulation in k-order matches
# torch.mm's float64 sequential reduction element-for-element.
@triton.jit
def _mm64_kernel(A, B, C, K, N):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    base_a = pid_m * K
    base_b = pid_n * K
    acc = tl.zeros((), dtype=tl.float64)
    for k in range(K):
        a = tl.load(A + base_a + k)
        b = tl.load(B + base_b + k)
        acc += a * b
    tl.store(C + pid_m * N + pid_n, acc)


# Row-wise softmax over the (M,N) fp64 matrix (axis=1), written back as fp64.
# exp(x-max) and the 128-value fp64 sum match torch float64 softmax bitwise.
@triton.jit
def _softmax64_kernel(X, N, NPOW2: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, NPOW2)
    mask = offs_n < N
    x = tl.load(X + pid_m * N + offs_n, mask=mask, other=float('-inf'))
    mx = tl.max(x, 0)
    e = tl.exp(x - mx)
    s = tl.sum(e, 0)
    p = e / s
    tl.store(X + pid_m * N + offs_n, p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        M = input_tensor.shape[0]
        N = self.output_features
        K = self.input_features
        device = input_tensor.device

        x64 = input_tensor.to(torch.float64)
        w64 = self.weight.to(torch.float64)

        # mm = input @ weight.T  (fp64)
        mm = torch.empty((M, N), device=device, dtype=torch.float64)
        _mm64_kernel[(M, N)](x64, w64, mm, K, N)

        # softmax over dim=1 of mm (fp64)
        _softmax64_kernel[(M,)](mm, N, NPOW2=triton.next_power_of_2(N))
        return mm
