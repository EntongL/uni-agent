import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d1x1_relu_kernel(X, W, Y,
                           M, N, K,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """1x1 Conv2d + ReLU as an implicit GEMM over (N*H*W) rows.

    out[m, n] = sum_k x[m, k] * w[n, k];  then relu.  x is viewed as (M, K)
    (M = N*H*W, K = C_in), w as (N, K) (N = C_out, K = C_in).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_ptr = X + rm[:, None] * K + rk[None, :]
    w_ptr = W + rn[:, None] * K + rk[None, :]
    mm = rm[:, None] < M
    mn = rn[:, None] < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k in range(0, K, BK):
        x = tl.load(x_ptr, mask=mm & (rk[None, :] < K - k), other=0.0)
        w = tl.load(w_ptr, mask=mn & (rk[None, :] < K - k), other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptr += BK
        w_ptr += BK

    acc = tl.maximum(acc, 0.0)
    out_ptr = Y + rm[:, None] * N + rn[None, :]
    tl.store(out_ptr, acc, mask=mm & (rn[None, :] < N))


@triton.jit
def _minimum_kernel(X, Y, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.minimum(x, 0.5)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False),
            nn.ReLU(),
        )
        for _ in range(layer_config[0]):
            self.layers.append(nn.Conv2d(out_channels, out_channels, 1, stride=1, padding=0, bias=False))
            self.layers.append(nn.ReLU())

    def forward(self, x):
        # Each Conv2d(1x1) + ReLU block is computed by a Triton implicit-GEMM kernel.
        for layer in self.layers:
            if isinstance(layer, nn.Conv2d):
                w = layer.weight  # (C_out, C_in, 1, 1)
                N, Cin, H, Wd = x.shape
                Cout = w.shape[0]
                M = N * H * Wd
                BM = 16
                BN = 16
                BK = 16
                grid = (triton.cdiv(M, BM), triton.cdiv(Cout, BN))
                out = torch.empty((N, Cout, H, Wd), dtype=x.dtype, device=x.device)
                _conv2d1x1_relu_kernel[grid](
                    x, w, out, M, Cout, Cin, BM=BM, BN=BN, BK=BK,
                )
                x = out
            else:
                x = torch.nn.functional.relu(x)
        # torch.minimum(x, 0.5) via a Triton elementwise kernel.
        total = x.numel()
        y = torch.empty_like(x)
        BLOCK = 256
        _minimum_kernel[(triton.cdiv(total, BLOCK),)](x, y, total, BLOCK=BLOCK)
        return y
