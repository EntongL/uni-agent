import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_full_kernel(Xptr, Wptr, Bptr, TMPptr,
                     H, D, DH,
                     BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr):
    """Compute g = x1*sigmoid(x2) of length DH into TMP.
       y[:,d] = sum_h W[d,h]*x[h] + B[d];  x1=y[:,d], x2=y[:,d+DH]."""
    d = tl.arange(0, BLOCK_D)
    dm = d < DH
    x1idx = d
    x2idx = DH + d

    acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for s0 in tl.range(0, H, BLOCK_H):
        sb = s0 + tl.arange(0, BLOCK_H)
        sbm = sb < H
        xb = tl.load(Xptr + sb, mask=sbm, other=0.0)
        w1 = tl.load(Wptr + x1idx[:, None] * H + sb[None, :],
                     mask=dm[:, None] & sbm[None, :], other=0.0)
        w2 = tl.load(Wptr + x2idx[:, None] * H + sb[None, :],
                     mask=dm[:, None] & sbm[None, :], other=0.0)
        acc1 += tl.sum(w1 * xb[None, :], 1)
        acc2 += tl.sum(w2 * xb[None, :], 1)
    b1 = tl.load(Bptr + x1idx, mask=dm, other=0.0)
    b2 = tl.load(Bptr + x2idx, mask=dm, other=0.0)
    acc1 += b1
    acc2 += b2
    g = acc1 * tl.sigmoid(acc2)
    tl.store(TMPptr + d, g, mask=dm)


@triton.jit
def _scatter_diag_kernel(TMPptr, OPtr, DH,
                         BLOCK_D: tl.constexpr):
    """out[i,j] = TMP[i] if i==j else 0 ; out is (DH,DH)."""
    pid_i = tl.program_id(0)
    j = tl.arange(0, BLOCK_D)
    jm = j < DH
    diagv = tl.load(TMPptr + pid_i)
    val = tl.where(j == pid_i, diagv, 0.0)
    tl.store(OPtr + pid_i * DH + j, val, mask=jm)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        H = x.shape[1]
        D = self.glu.weight.shape[0]
        DH = D // 2
        dev = x.device

        tmp = torch.empty((DH,), dtype=x.dtype, device=dev)
        out = torch.empty((DH, DH), dtype=x.dtype, device=dev)

        BLOCK_D1 = triton.next_power_of_2(DH)
        BLOCK_H = min(triton.next_power_of_2(H), 128)
        _glu_full_kernel[(1,)](
            x, self.glu.weight, self.glu.bias, tmp,
            H, D, DH,
            BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D1,
        )
        BLOCK_D2 = triton.next_power_of_2(DH)
        _scatter_diag_kernel[(DH,)](
            tmp, out, DH,
            BLOCK_D=BLOCK_D2,
        )
        return out
