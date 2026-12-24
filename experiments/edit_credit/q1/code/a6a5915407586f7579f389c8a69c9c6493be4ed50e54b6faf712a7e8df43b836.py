import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                M, N,
                BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    # output half width is N//2; each half uses BN columns of the full N
    half_n = N // 2
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M

    # load x tile (M x N) -> sin
    x = tl.load(x_ptr + offs_m[:, None] * N + tl.arange(0, N)[None, :],
                mask=m_mask[:, None], other=0.0)
    x = tl.sin(x)

    # weight is (N, N) in row-major: dense.weight[out, in]
    # we need y[m, k] = sum_in x[m, in] * w[k, in]
    # load w tile for the two halves: rows [pid_n*BN : (pid_n+1)*BN] and
    # rows [half_n + pid_n*BN : half_n + (pid_n+1)*BN]
    w1 = tl.load(w_ptr + offs_n[:, None] * N + tl.arange(0, N)[None, :])
    w2 = tl.load(w_ptr + (half_n + offs_n)[:, None] * N + tl.arange(0, N)[None, :])

    # y1 = x @ w1^T  -> (BM, BN)
    y1 = tl.dot(x, tl.trans(w1))
    y2 = tl.dot(x, tl.trans(w2))

    b1 = tl.load(bias_ptr + offs_n)
    b2 = tl.load(bias_ptr + half_n + offs_n)
    y1 = y1 + b1[None, :]
    y2 = y2 + b2[None, :]

    # GLU: out = y1 * sigmoid(y2)
    out = y1 * tl.sigmoid(y2)

    tl.store(out_ptr + offs_m[:, None] * half_n + offs_n[None, :], out,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        # match reference param names/shape so evaluator init works
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        M = x.shape[0]
        N = self.in_features
        out = torch.empty((M, N // 2), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 32
        grid = ((M // BM) * ((N // 2) // BN),)
        _glu_kernel[grid](
            x, self.dense.weight, self.dense.bias, out,
            M, N, BM=BM, BN=BN,
        )
        return out
