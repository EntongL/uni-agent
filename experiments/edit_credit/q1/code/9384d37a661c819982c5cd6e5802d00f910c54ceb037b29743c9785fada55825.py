import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, Out,
                    B, M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    bid = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, K)

    # x1[b, m, k] flat = b*M*K + m*K + k  -> load (K, BM): row=k, col=m
    a_ptrs = X1 + bid * (M * K) + rm[None, :] * K + rk[:, None]
    # x2[b, k, n] flat = b*K*N + k*N + n  -> load (K, BN): row=k, col=n
    b_ptrs = X2 + bid * (K * N) + rk[:, None] * N + rn[None, :]

    a = tl.load(a_ptrs).to(tl.float32)
    b = tl.load(b_ptrs).to(tl.float32)

    acc = tl.sum(a[:, :, None] * b[:, None, :], 0)
    res = tl.exp(acc)

    out_ptrs = Out + bid * (M * N) + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, res)


def _launch(x1, x2, out):
    B, M, K = x1.shape
    _, _, N = x2.shape
    BM = triton.next_power_of_2(M)
    BN = triton.next_power_of_2(N)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
    _bmm_exp_kernel[grid](x1, x2, out, B, M, N, K, BM=BM, BN=BN)
    return out


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        N = x2.shape[2]
        xf = x1.to(torch.float32)
        yf = x2.to(torch.float32)
        out = torch.empty((B, M, N), device=x1.device, dtype=torch.float32)
        _launch(xf, yf, out)
        return out
