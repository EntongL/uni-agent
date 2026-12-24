import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_sigmoid_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    n_prog = tl.num_programs(0)
    for tile in tl.range(0, tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N), n_prog):
        pid_m = tile // tl.cdiv(N, BLOCK_N)
        pid_n = tile % tl.cdiv(N, BLOCK_N)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N
        x = tl.load(X + offs_m[:, None] * N + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        isnan = (x != x).to(tl.float32)
        y = 1.0 / (1.0 + tl.exp(-isnan))
        tl.store(Out + offs_m[:, None] * N + offs_n[None, :], y,
                 mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _linear_kernel(A, W, B, Out, M, K, N,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    n_prog = tl.num_programs(0)
    for tile in tl.range(0, tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N), n_prog):
        pid_m = tile // tl.cdiv(N, BLOCK_N)
        pid_n = tile % tl.cdiv(N, BLOCK_N)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
            w = tl.load(W + offs_n[None, :] * K + offs_k[:, None],
                        mask=mask_n[None, :] & mask_k[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(a[:, None, :] * w[None, :, :], axis=2)
        bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]
        tl.store(Out + offs_m[:, None] * N + offs_n[None, :], acc,
                 mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sigmoid_kernel(X, Out, N, BLOCK: tl.constexpr):
    n_prog = tl.num_programs(0)
    for tile in tl.range(0, tl.cdiv(N, BLOCK), n_prog):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        y = 1.0 / (1.0 + tl.exp(-x))
        tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.to(torch.float32)
        M, N = x.shape
        dev = x.device
        dt = torch.float32

        w1 = self.fc1.weight.to(dt)
        b1 = self.fc1.bias.to(dt)
        w2 = self.fc2.weight.to(dt)
        b2 = self.fc2.bias.to(dt)

        h = torch.empty((M, N), dtype=dt, device=dev)
        _isnan_sigmoid_kernel[(256,)](x, h, M, N, BLOCK_M=16, BLOCK_N=16)

        h1 = torch.empty((M, self.fc1.out_features), dtype=dt, device=dev)
        _linear_kernel[(256,)](h, w1, b1, h1,
                               M, self.fc1.in_features, self.fc1.out_features,
                               BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)

        h1s = torch.empty_like(h1)
        _sigmoid_kernel[(256,)](h1, h1s, h1.numel(), BLOCK=32)

        out = torch.empty((M, self.fc2.out_features), dtype=dt, device=dev)
        _linear_kernel[(256,)](h1s, w2, b2, out,
                               M, self.fc2.in_features, self.fc2.out_features,
                               BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)
        return out


Model = ModelNew
