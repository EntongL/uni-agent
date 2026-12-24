import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (matching torch.nn.SELU / nn.functional.selu)
ALPHA: tl.constexpr = 1.6732632423543772
SCALE: tl.constexpr = 1.0507009873554805


@triton.jit
def _fused_fc1_selu_relu_fc2(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                             M, K,
                             H: tl.constexpr, N: tl.constexpr,
                             BM: tl.constexpr, BN: tl.constexpr,
                             BK: tl.constexpr):
    # out = ( relu( SELU( x @ W1^T + b1 ) ) @ W2^T + b2 )
    # x: (M, K), W1: (H, K), b1: (H,), W2: (N, H), b2: (N,), out: (M, N)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_n = tl.cdiv(N, BN)

    for tile in range(pid, tl.cdiv(M, BM) * num_n, npg):
        pid_m = tile // num_n
        pid_n = tile % num_n
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < N
        offs_h = tl.arange(0, H)

        # hidden[m, h] = relu( SELU( x @ W1^T + b1 ) )
        hidden = tl.zeros((BM, H), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < K
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w1 = tl.load(
                w1_ptr + offs_h[:, None] * K + offs_k[None, :],
                mask=mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            hidden += tl.dot(x, tl.trans(w1))

        bias1 = tl.load(b1_ptr + offs_h).to(tl.float32)
        hidden = hidden + bias1[None, :]
        # SELU(z) = scale * (alpha*exp(z) - alpha) if z < 0 else scale * z
        s = tl.where(hidden < 0, ALPHA * tl.exp(hidden) - ALPHA, hidden)
        s = SCALE * s
        # Threshold(0, 0) == relu
        s = tl.maximum(s, 0.0)

        # out = hidden @ W2^T + b2
        w2 = tl.load(
            w2_ptr + offs_n[:, None] * H + offs_h[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(s, tl.trans(w2))
        bias2 = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias2[None, :]

        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        M, K = x.shape
        H = self.fc1.out_features
        N = self.fc2.out_features
        dev = x.device
        out = torch.empty((M, N), dtype=x.dtype, device=dev)
        if M == 0 or N == 0 or K == 0 or H == 0:
            return out

        BM = 32
        BN = 16
        BK = 32
        grid = (256,)
        _fused_fc1_selu_relu_fc2[grid](
            x, self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias, out,
            M, K,
            H=H, N=N, BM=BM, BN=BN, BK=BK,
        )
        return out
