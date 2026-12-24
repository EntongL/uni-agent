import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer1_kernel(X, W1, B1, H,
                   M,
                   K1: tl.constexpr,
                   N1: tl.constexpr,
                   BLOCK_N1: tl.constexpr,
                   BLOCK_K: tl.constexpr):
    # h[m, n] = sum_k x[m, k] * W1[n, k] + B1[n]
    # grid: (B, cdiv(N1, BLOCK_N1)); each program computes a BLOCK_N1 slice of
    # the hidden row, accumulating over K in unmasked BLOCK_K chunks.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n1 = pid_n * BLOCK_N1 + tl.arange(0, BLOCK_N1)
    mask_n1 = offs_n1 < N1
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_N1,), dtype=X.dtype.element_ty)
    for k0 in range(0, K1, BLOCK_K):
        offs_kc = k0 + offs_k
        x = tl.load(X + pid_m.to(tl.int32) * K1 + offs_kc)
        # W1[n, k] -> (BLOCK_N1, BLOCK_K); unmasked (BLOCK_K divides K1, and the
        # x row load is always valid so any unused column contributes 0).
        w1 = tl.load(W1 + offs_n1[:, None].to(tl.int32) * K1 + offs_kc[None, :])
        acc += tl.sum(w1 * x[None, :], axis=1)

    b1 = tl.load(B1 + offs_n1, mask=mask_n1, other=0.0)
    acc = acc + b1
    tl.store(H + pid_m.to(tl.int32) * N1 + offs_n1, acc, mask=mask_n1)


@triton.jit
def _layer2_kernel(H, W2, B2, Y,
                   M,
                   N1: tl.constexpr,
                   N2: tl.constexpr,
                   BLOCK_N2: tl.constexpr,
                   BLOCK_K: tl.constexpr):
    # y[m, n] = sum_j h[m, j] * W2[n, j] + B2[n]
    # grid: (B, cdiv(N2, BLOCK_N2)); each program computes a BLOCK_N2 slice of
    # the output row, accumulating over the hidden dim in unmasked BLOCK_K chunks.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n2 = pid_n * BLOCK_N2 + tl.arange(0, BLOCK_N2)
    mask_n2 = offs_n2 < N2
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_N2,), dtype=H.dtype.element_ty)
    for k0 in range(0, N1, BLOCK_K):
        offs_kc = k0 + offs_k
        h = tl.load(H + pid_m.to(tl.int32) * N1 + offs_kc)
        # W2[n, j] -> (BLOCK_N2, BLOCK_K); unmasked (BLOCK_K divides N1, and the
        # h row load is always valid so any unused column contributes 0).
        w2 = tl.load(W2 + offs_n2[:, None].to(tl.int32) * N1 + offs_kc[None, :])
        acc += tl.sum(w2 * h[None, :], axis=1)

    b2 = tl.load(B2 + offs_n2, mask=mask_n2, other=0.0)
    acc = acc + b2
    tl.store(Y + pid_m.to(tl.int32) * N2 + offs_n2, acc, mask=mask_n2)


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

        _layer1_kernel[(B, triton.cdiv(N1, 128))](
            x, self.weight1, self.bias1, h,
            B, K1=K1, N1=N1, BLOCK_N1=128, BLOCK_K=64,
        )
        _layer2_kernel[(B, triton.cdiv(N2, 128))](
            h, self.weight2, self.bias2, y,
            B, N1=N1, N2=N2, BLOCK_N2=128, BLOCK_K=64,
        )
        return y


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [128, 256, 512]
