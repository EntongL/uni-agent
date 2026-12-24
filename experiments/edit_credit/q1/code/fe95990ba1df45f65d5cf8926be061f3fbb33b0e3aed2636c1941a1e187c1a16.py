import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sl_kernel(Xp, Wp, BLp, BOp,
               M, N,
               K: tl.constexpr,
               MBLK: tl.constexpr,
               NBLK: tl.constexpr,
               KBLK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    m_offs = pm * MBLK + tl.arange(0, MBLK)
    n_offs = pn * NBLK + tl.arange(0, NBLK)
    mmask = m_offs < M
    k_offs = tl.arange(0, KBLK)
    acc = tl.zeros((MBLK, NBLK), dtype=Xp.dtype.element_ty)
    for kb in tl.range(0, K, KBLK):
        kmask2 = (kb + k_offs) < K
        x2 = tl.load(Xp + m_offs[:, None] * K + (kb + k_offs)[None, :],
                     mask=mmask[:, None] & kmask2[None, :], other=0.0)
        sig = tl.sigmoid(x2)  # [MBLK, KBLK]
        w = tl.load(Wp + (kb + k_offs)[:, None] * N + n_offs[None, :],
                    mask=kmask2[:, None], other=0.0)  # [KBLK, NBLK]
        acc += tl.dot(sig, w)
    bl = tl.load(BLp + n_offs)
    acc += bl[None, :]
    tl.store(BOp + m_offs[:, None] * N + n_offs[None, :], acc,
             mask=mmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.N = input_size

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.N
        w = self.linear.weight  # [N, K], out[m,n]=sum_k W[n,k]*sig[m,k]
        b_lin = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        MBLK = min(16, triton.next_power_of_2(M))
        NBLK = min(64, triton.next_power_of_2(N))
        KBLK = min(32, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, MBLK), triton.cdiv(N, NBLK))
        _sl_kernel[grid](x, w, b_lin, out, M, N, K=K,
                         MBLK=MBLK, NBLK=NBLK, KBLK=KBLK)
        return out + self.bias


def get_inputs():
    return [torch.randn(16, 64)]


def get_init_inputs():
    return [64, (64,)]
