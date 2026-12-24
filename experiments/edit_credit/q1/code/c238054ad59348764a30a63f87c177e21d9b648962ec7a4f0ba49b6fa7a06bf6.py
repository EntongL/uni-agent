import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_round_f32_kernel(Xp, Wp, Bp, Op,
                             M, K, N,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    msk = om < M
    nsk = on < N
    kk = tl.arange(0, BK)
    kmk = kk < K
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, K, BK):
        kkb = kb + kk
        kkmm = kkb < K
        xm = tl.load(Xp + om[:, None] * K + kkb[None, :], mask=msk[:, None] & kkmm[None, :], other=0.0)
        wm = tl.load(Wp + on[:, None] * K + kkb[None, :], mask=nsk[:, None] & kkmm[None, :], other=0.0)
        acc = tl.dot(xm, tl.trans(wm), acc)
    bv = tl.load(Bp + on, mask=nsk, other=0.0)
    acc = acc + bv[None, :]
    ai = acc.to(tl.int32)
    fr = ai.to(tl.float32) - acc
    rt = tl.where(fr == 0.5, tl.where((ai & 1) == 0, ai, ai + 1), tl.where(fr < 0.5, ai, ai + 1))
    tl.store(Op + om[:, None] * N + on[None, :], rt.to(Op.dtype.element_ty), mask=msk[:, None] & nsk[None, :])


def _run_linear_round(x, weight, bias, opdt):
    xf = x.contiguous()
    M, K = xf.shape
    N = weight.shape[0]
    xfp = xf.view(-1).to(torch.float32)
    wp = weight.view(-1).to(torch.float32)
    bp = bias.view(-1).to(torch.float32)
    out = torch.empty((M, N), dtype=torch.float32, device=xf.device)
    op = out.view(-1)
    BK = triton.next_power_of_2(max(K, 16))
    BM = max(16, triton.next_power_of_2(M))
    BN = max(16, triton.next_power_of_2(N))
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_round_f32_kernel[grid](xfp, wp, bp, op, M, K, N, BM=BM, BN=BN, BK=BK)
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return _run_linear_round(x, self.linear.weight, self.bias, x.dtype)


batch_size = 16
in_features = 8
out_features = 4
bias_shape = (out_features,)


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features, bias_shape]
