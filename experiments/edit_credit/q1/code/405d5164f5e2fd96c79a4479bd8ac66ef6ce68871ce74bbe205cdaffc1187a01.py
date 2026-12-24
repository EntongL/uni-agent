import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _two_layer_kernel(X, W1, B1, W2, B2, Y,
                      M,
                      K1: tl.constexpr,
                      N1: tl.constexpr,
                      N2: tl.constexpr,
                      BLOCK_M: tl.constexpr,
                      BLOCK_N1: tl.constexpr,
                      BLOCK_N2: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n2 = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n2 = pid_n2 * BLOCK_N2 + tl.arange(0, BLOCK_N2)
    offs_k1 = tl.arange(0, K1)

    mask_m = offs_m < M
    mask_n2 = offs_n2 < N2
    mask_m1 = mask_m[:, None]
    mask_n2_1 = mask_n2[None, :]

    # x tile: (BLOCK_M, K1), X row-major [M, K1]
    x_ptrs = X + offs_m.to(tl.int32)[:, None] * K1 + offs_k1[None, :]
    x = tl.load(x_ptrs, mask=mask_m1, other=0.0)

    # y[m, n2] = sum_j (sum_k x[m,k]*W1[j,k] + B1[j]) * W2[n2,j] + B2[n2]
    #          = sum_j sum_k x[m,k]*W1[j,k]*W2[n2,j] + sum_j B1[j]*W2[n2,j] + B2[n2]
    # The only reduction is over j (fold k into the x*W1 factor, no 3D materialization).
    acc = tl.zeros((BLOCK_M, BLOCK_N2), dtype=tl.float32)
    for j in range(0, N1, BLOCK_N1):
        offs_j = j + tl.arange(0, BLOCK_N1)
        # W1 tile (BLOCK_N1, K1), W1 row-major [N1, K1]
        w1_ptrs = W1 + offs_j[None, :].to(tl.int32) * K1 + offs_k1[:, None]
        w1 = tl.load(w1_ptrs)
        # W2 tile (BLOCK_N2, BLOCK_N1), W2 row-major [N2, N1]
        w2_ptrs = W2 + offs_n2[None, :].to(tl.int32) * N1 + offs_j[:, None]
        w2 = tl.load(w2_ptrs)
        # (BLOCK_M, BLOCK_N2, K1, BLOCK_N1): x[m,k] * W1[j,k] * W2[n2,j]
        t = x[:, None, :, None] * w1[None, None, :, :] * w2[None, :, None, :]
        acc = tl.sum(t, axis=3) + acc  # reduce j -> (BLOCK_M, BLOCK_N2, K1)

    # bias1 term: sum_j B1[j]*W2[n2,j]
    b1 = tl.load(B1 + tl.arange(0, BLOCK_N1))
    b1w2 = tl.sum(b1[None, :, None] * w2, axis=1)  # (BLOCK_N2, K1)
    acc = acc + b1w2[None, :, :]

    # sum over k then add bias2
    b2 = tl.load(B2 + offs_n2)
    acc = tl.sum(acc, axis=2) + b2[None, :]  # (BLOCK_M, BLOCK_N2)

    y_ptrs = Y + offs_m.to(tl.int32)[:, None] * N2 + offs_n2[None, :]
    tl.store(y_ptrs, acc, mask=mask_m1 & mask_n2_1)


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

        y = torch.empty((B, N2), dtype=x.dtype, device=x.device)

        BLOCK_M = 8
        BLOCK_N1 = 16
        BLOCK_N2 = 16
        grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(N2, BLOCK_N2))
        _two_layer_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, y,
            B,
            K1=K1,
            N1=N1,
            N2=N2,
            BLOCK_M=BLOCK_M,
            BLOCK_N1=BLOCK_N1,
            BLOCK_N2=BLOCK_N2,
        )
        return y


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [128, 256, 512]
