import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, S, N_IN: tl.constexpr):
    row = tl.program_id(0)
    in_off = tl.arange(0, N_IN)
    xv = tl.load(X + row * N_IN + in_off)
    xv = xv - tl.max(xv, 0)
    exv = tl.exp(xv)
    exv = exv / tl.sum(exv, 0)
    exv = tl.maximum(exv, 0.0)
    tl.store(S + row * N_IN + in_off, exv)


@triton.jit
def _matmul_kernel(S, W, Bias, Out, N_IN: tl.constexpr, N_OUT, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N_OUT // BN
    rowb = pid // num_n
    jcol = (pid % num_n) * BN
    i_off = rowb * BM + tl.arange(0, BM)
    j_off = jcol + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=S.dtype)
    for k in range(0, N_IN, BK):
        a = tl.load(S + i_off[:, None] * N_IN + k + tl.arange(0, BK)[None, :])
        b = tl.load(W + j_off[None, :] * N_IN + k + tl.arange(0, BK)[:, None])
        acc += a @ b
    res = acc + tl.load(Bias + j_off)[None, :]
    tl.store(Out + i_off[:, None] * N_OUT + j_off[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_out = self.fc.out_features
        n_in = x.shape[1]
        dev = x.device
        S = torch.empty((n_rows, n_in), device=dev, dtype=x.dtype)
        out = torch.empty((n_rows, n_out), device=dev, dtype=x.dtype)
        _softmax_kernel[(n_rows,)](x, S, n_in, num_warps=8)
        BM, BN, BK = 64, 128, 128
        num_n = n_out // BN
        grid = ((n_rows // BM) * num_n,)
        _matmul_kernel[grid](S, self.fc.weight, self.fc.bias, out, n_in, n_out, BM, BN, BK, num_warps=8)
        return out
