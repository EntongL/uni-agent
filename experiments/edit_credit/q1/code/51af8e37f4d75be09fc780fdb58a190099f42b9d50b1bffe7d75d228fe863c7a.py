import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(Xp, Wp, Bp, Op,
                         M, K, N,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_off < M
    n_mask = n_off < N
    k_off = tl.arange(0, BLOCK_K)
    k_mask = k_off < K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=Xp.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        kk = _k * BLOCK_K + k_off
        kk_mask = kk < K
        x_ptr = Xp + m_off[:, None] * K + kk[None, :]
        w_ptr = Wp + n_off[:, None] * K + kk[None, :]
        xm = tl.load(x_ptr, mask=m_mask[:, None] & kk_mask[None, :], other=0.0)
        wm = tl.load(w_ptr, mask=n_mask[:, None] & kk_mask[None, :], other=0.0)
        acc += tl.dot(xm, tl.trans(wm))
    b_val = tl.load(Bp + n_off, mask=n_mask, other=0.0)
    acc += b_val[None, :]
    acc = tl.math.round(acc)
    o_ptr = Op + m_off[:, None] * N + n_off[None, :]
    tl.store(o_ptr, acc, mask=m_mask[:, None] & n_mask[None, :])


def _run_linear_round(x, weight, bias):
    xf = x.contiguous()
    M, K = xf.shape
    N = weight.shape[0]
    xfp = xf.view(-1).to(torch.float32)
    wp = weight.view(-1).to(torch.float32)
    bp = bias.view(-1).to(torch.float32)
    out = torch.empty((M, N), dtype=torch.float32, device=xf.device)
    op = out.view(-1)
    BK = triton.next_power_of_2(max(K, 16))
    BM = triton.next_power_of_2(max(M, 16))
    BN = triton.next_power_of_2(max(N, 16))
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_round_kernel[grid](
        xfp, wp, bp, op,
        M, K, N,
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
    )
    return out.to(xf.dtype)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return _run_linear_round(x, self.linear.weight, self.bias)


batch_size = 16
in_features = 8
out_features = 4
bias_shape = (out_features,)


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features, bias_shape]
