import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer1_kernel(X, W1, B1, H,
                   M,
                   K1: tl.constexpr,
                   N1: tl.constexpr,
                   BLOCK_M: tl.constexpr,
                   BLOCK_N1: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n1 = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n1 = pid_n1 * BLOCK_N1 + tl.arange(0, BLOCK_N1)
    offs_k1 = tl.arange(0, K1)

    mask_m = offs_m < M
    mask_n1 = offs_n1 < N1

    # x[m, k]  (BLOCK_M, K1)
    x_ptrs = X + offs_m.to(tl.int32)[:, None] * K1 + offs_k1[None, :]
    x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)

    # w1[j, k]  (BLOCK_N1, K1), W1 row-major [N1, K1]
    w1_ptrs = W1 + offs_n1[None, :].to(tl.int32) * K1 + offs_k1[:, None]
    w1 = tl.load(w1_ptrs)

    # h[m, j] = sum_k x[m,k]*W1[j,k]  -> reduce axis 1 (K)
    h = tl.sum(x[:, :, None] * w1[None, :, :], axis=1)  # (BLOCK_M, BLOCK_N1)

    b1 = tl.load(B1 + offs_n1)
    h = h + b1[None, :]

    h_ptrs = H + offs_m.to(tl.int32)[:, None] * N1 + offs_n1[None, :]
    tl.store(h_ptrs, h, mask=mask_m[:, None] & mask_n1[None, :])


@triton.jit
def _layer2_kernel(H, W2, B2, Y,
                   M,
                   N1: tl.constexpr,
                   N2: tl.constexpr,
                   BLOCK_M: tl.constexpr,
                   BLOCK_N2: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n2 = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n2 = pid_n2 * BLOCK_N2 + tl.arange(0, BLOCK_N2)
    offs_n1 = tl.arange(0, N1)

    mask_m = offs_m < M
    mask_n2 = offs_n2 < N2

    # h[m, j]  (BLOCK_M, N1)
    h_ptrs = H + offs_m.to(tl.int32)[:, None] * N1 + offs_n1[None, :]
    h = tl.load(h_ptrs, mask=mask_m[:, None], other=0.0)

    # w2[n2, j]  (BLOCK_N2, N1), W2 row-major [N2, N1]
    w2_ptrs = W2 + offs_n2[None, :].to(tl.int32) * N1 + offs_n1[:, None]
    w2 = tl.load(w2_ptrs)

    # y[m, n2] = sum_j h[m,j]*W2[n2,j]  -> reduce axis 2 (j)
    y = tl.sum(h[:, None, :] * w2[None, :, :], axis=2)  # (BLOCK_M, BLOCK_N2)

    b2 = tl.load(B2 + offs_n2)
    y = y + b2[None, :]

    y_ptrs = Y + offs_m.to(tl.int32)[:, None] * N2 + offs_n2[None, :]
    tl.store(y_ptrs, y, mask=mask_m[:, None] & mask_n2[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        K1 = self.input_features
        N1 = self.hidden_features
        N2 = self.output_features

        h = torch.empty((B, N1), dtype=x.dtype, device=x.device)
        y = torch.empty((B, N2), dtype=x.dtype, device=x.device)

        _layer1_kernel[(triton.cdiv(B, 8), triton.cdiv(N1, 32))](
            x, self.weight1, self.bias1, h,
            B, K1=K1, N1=N1, BLOCK_M=8, BLOCK_N1=32,
        )
        _layer2_kernel[(triton.cdiv(B, 8), triton.cdiv(N2, 32))](
            h, self.weight2, self.bias2, y,
            B, N1=N1, N2=N2, BLOCK_M=8, BLOCK_N2=32,
        )
        return y


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [128, 256, 512]
