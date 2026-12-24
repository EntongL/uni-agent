import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sl_kernel(Xp, Wp, BLp, SBp, BOp,
               M,
               N: tl.constexpr,
               K: tl.constexpr,
               KBLK: tl.constexpr):
    m = tl.program_id(0)
    n_offs = tl.arange(0, N)
    # W stored [N, K] row-major: W[n, k] at Wp + n*K + k
    # out[m,n] = sum_k W[n,k] * sigmoid(x[m,k]) + b_lin[n] + selfbias[n]
    acc = tl.zeros((N,), dtype=Xp.dtype.element_ty)
    for kb in tl.range(0, K, KBLK):
        k_offs = kb + tl.arange(0, KBLK)
        kmask = k_offs < K
        s = tl.load(Xp + m * K + k_offs, mask=kmask, other=0.0)
        s = tl.sigmoid(s)
        # wcol[k, n] = W[n, k]
        wcol = tl.load(Wp + n_offs[None, :] * K + k_offs[:, None],
                       mask=kmask[:, None], other=0.0)  # [KBLK, N]
        acc += tl.sum(wcol * s[:, None], 0)
    bl = tl.load(BLp + n_offs)
    sb = tl.load(SBp + n_offs)
    acc += bl + sb
    tl.store(BOp + m * N + n_offs, acc)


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
        w = self.linear.weight  # [N, K], W[n,k] at n*K+k
        b_lin = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        KBLK = min(32, triton.next_power_of_2(K))
        grid = (M,)
        _sl_kernel[grid](x, w, b_lin, self.bias, out, M, N=N, K=K, KBLK=KBLK)
        return out


def get_inputs():
    return [torch.randn(16, 64)]


def get_init_inputs():
    return [64, (64,)]
