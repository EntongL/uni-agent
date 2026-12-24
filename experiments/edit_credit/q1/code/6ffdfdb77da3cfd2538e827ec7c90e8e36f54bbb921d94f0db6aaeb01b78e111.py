import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_sigmoid_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float64)
    isnan = x != x
    v = tl.where(isnan, 1.0, 0.0)
    out = 1.0 / (1.0 + tl.exp(-v))
    tl.store(OUT + offs, out.to(tl.float32), mask=mask)


@triton.jit
def _linear_kernel(A, B, Bias, OUT,
                   M, K, N,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # A: [M, K], B: [N, K] (nn.Linear weight), Bias: [N], OUT: [M, N]
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float64)
        b = tl.load(B + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float64)
        acc += a[:, :, None] * b[None, :, :]

    bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float64)
    acc = acc + bias[None, :]
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float32),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sigmoid_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float64)
    out = 1.0 / (1.0 + tl.exp(-x))
    tl.store(OUT + offs, out.to(tl.float32), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        M, K = x.shape

        # isnan + sigmoid on input
        s1 = torch.empty_like(x, dtype=torch.float32)
        N1 = x.numel()
        _isnan_sigmoid_kernel[(triton.cdiv(N1, 256),)](x, s1, N1, BLOCK=256)

        # fc1
        h1 = torch.empty((M, self.fc1.out_features), device=dev, dtype=torch.float32)
        w1 = self.fc1.weight.detach()
        b1 = self.fc1.bias.detach()
        BM, BN, BK = 16, 16, 16
        _linear_kernel[(triton.cdiv(M, BM) * triton.cdiv(self.fc1.out_features, BN),)](
            s1, w1, b1, h1, M, K, self.fc1.out_features,
            BM=BM, BN=BN, BK=BK)

        # sigmoid on h1
        h1s = torch.empty_like(h1, dtype=torch.float32)
        N2 = h1.numel()
        _sigmoid_kernel[(triton.cdiv(N2, 256),)](h1, h1s, N2, BLOCK=256)

        # fc2
        out = torch.empty((M, self.fc2.out_features), device=dev, dtype=torch.float32)
        w2 = self.fc2.weight.detach()
        b2 = self.fc2.bias.detach()
        _linear_kernel[(triton.cdiv(M, BM) * triton.cdiv(self.fc2.out_features, BN),)](
            h1s, w2, b2, out, M, self.fc1.out_features, self.fc2.out_features,
            BM=BM, BN=BN, BK=BK)

        return out
