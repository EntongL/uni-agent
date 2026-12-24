import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_kernel(X, Out, n, BLOCK: tl.constexpr):
    for start in range(0, n, tl.num_programs(0) * BLOCK):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(X + offs, mask=mask)
        out = tl.where(x != x, 1.0, 0.0)
        tl.store(Out + offs, out, mask=mask)


@triton.jit
def _sigmoid_kernel(X, Out, n, BLOCK: tl.constexpr):
    for start in range(0, n, tl.num_programs(0) * BLOCK):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(X + offs, mask=mask).to(tl.float32)
        out = tl.sigmoid(x)
        tl.store(Out + offs, out, mask=mask)


@triton.jit
def _linear_kernel(X, W, B, Out,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # X: [M, K] row-major, W: [N, K] row-major (PyTorch Linear weight), B: [N]
    # out = X @ W^T + B -> [M, N]
    for start_m in range(0, M, tl.num_programs(0) * BM):
        for start_n in range(0, N, BN):
            offs_m = start_m + tl.program_id(0) * BM + tl.arange(0, BM)
            offs_n = start_n + tl.arange(0, BN)
            mask_m = offs_m < M
            mask_n = offs_n < N

            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k in range(0, tl.cdiv(K, BK)):
                offs_k = k * BK + tl.arange(0, BK)
                mask_k = offs_k < K
                a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                            mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                            mask=mask_n[:, None] & mask_k[None, :], other=0.0)
                acc += tl.dot(a, tl.trans(w))

            bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bias[None, :]
            out_mask = mask_m[:, None] & mask_n[None, :]
            tl.store(Out + offs_m[:, None] * N + offs_n[None, :], acc, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, output_size)
        self.batch_size = 16

    def forward(self, x):
        x = x.contiguous()
        B, K = x.shape

        isnan_out = torch.empty(B, K, device=x.device, dtype=torch.float32)
        _isnan_kernel[(256,)](x, isnan_out, B * K, BLOCK=256)

        sig1 = torch.empty(B, K, device=x.device, dtype=torch.float32)
        _sigmoid_kernel[(256,)](isnan_out, sig1, B * K, BLOCK=256)

        H = self.fc1.out_features
        fc1_out = torch.empty(B, H, device=x.device, dtype=torch.float32)
        _linear_kernel[(1,)](
            sig1, self.fc1.weight, self.fc1.bias, fc1_out,
            B, H, K, BM=16, BN=16, BK=16)

        sig2 = torch.empty(B, H, device=x.device, dtype=torch.float32)
        _sigmoid_kernel[(256,)](fc1_out, sig2, B * H, BLOCK=256)

        O = self.fc2.out_features
        fc2_out = torch.empty(B, O, device=x.device, dtype=torch.float32)
        _linear_kernel[(1,)](
            sig2, self.fc2.weight, self.fc2.bias, fc2_out,
            B, O, H, BM=16, BN=16, BK=16)

        return fc2_out
