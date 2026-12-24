import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sl_kernel(Xp, Wp, BLp, BOp,
               N,
               K: tl.constexpr,
               NBLK: tl.constexpr,
               KBLK: tl.constexpr):
    row = tl.program_id(0)
    c0 = tl.program_id(1)
    n_offs = c0 * NBLK + tl.arange(0, NBLK)
    k_offs = tl.arange(0, KBLK)
    acc = tl.zeros((NBLK,), dtype=Xp.dtype.element_ty)
    for kb in tl.range(0, K, KBLK):
        kmask2 = (kb + k_offs) < K
        w = tl.load(Wp + (kb + k_offs) * N + n_offs, mask=kmask2[:, None], other=0.0)
        s = tl.load(Xp + row * K + (kb + k_offs), mask=kmask2, other=0.0)
        s = tl.sigmoid(s)
        acc += tl.sum(w * s[:, None], 0)
    bl = tl.load(BLp + n_offs)
    acc += bl
    tl.store(BOp + row * N + n_offs, acc)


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
        w = self.linear.weight  # [N, K], out[n,k]=sum_k W[n,k]*sig[k]
        b_lin = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        NBLK = min(32, triton.next_power_of_2(N))
        KBLK = min(32, triton.next_power_of_2(K))
        grid = (M, triton.cdiv(N, NBLK))
        _sl_kernel[grid](x, w, b_lin, out, N, K=K, NBLK=NBLK, KBLK=KBLK)
        return out + self.bias


def get_inputs():
    return [torch.randn(16, 64)]


def get_init_inputs():
    return [64, (64,)]
