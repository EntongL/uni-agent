import torch
import torch.nn as nn
import triton
import triton.language as tl

# SELU constants (PyTorch F.selu defaults)
_SELU_ALPHA = 1.6732632423543772848170429916717
_SELU_SCALE = 1.0507009873554804934193349852946


@triton.jit
def _bilinear_selu_kernel(
    x_ptr,          # [NS, IF]
    W_ptr,          # [OF, IF, IF]
    b_ptr,          # [OF]
    out_ptr,        # [NS, OF]
    NS, IF, OF,
    J_BLK: tl.constexpr,
    K_BLK: tl.constexpr,
    ALPHA: tl.constexpr,
    SCALE: tl.constexpr,
):
    s = tl.program_id(0)
    xrow = x_ptr + s * IF

    # y[o] = sum_j sum_k x[j]*W[o,j,k]*x[k] + b[o] for all o in [OF], per sample s.
    OFT: tl.constexpr = OF
    offs_o = tl.arange(0, OFT)

    acc = tl.zeros((OFT,), dtype=x_ptr.dtype.element_ty)
    for j0 in tl.range(0, IF, J_BLK):
        jj = j0 + tl.arange(0, J_BLK)          # [J_BLK]
        xj = tl.load(xrow + jj)                # [J_BLK]
        for k0 in tl.range(0, IF, K_BLK):
            kk = k0 + tl.arange(0, K_BLK)      # [K_BLK]
            xk = tl.load(xrow + kk)            # [K_BLK]
            Wo = W_ptr + offs_o[:, None, None] * (IF * IF) \
                       + jj[None, :, None] * IF \
                       + kk[None, None, :]     # [OFT, J_BLK, K_BLK]
            wblk = tl.load(Wo)                 # [OFT, J_BLK, K_BLK]
            prod = wblk * (xj[None, :, None] * xk[None, None, :])  # [OFT, J_BLK, K_BLK]
            acc += tl.sum(tl.sum(prod, axis=2), axis=1)  # reduce k then j -> [OFT]

    y = acc + tl.load(b_ptr + offs_o)          # [OFT]

    pos = y > 0
    selu_pos = SCALE * y
    selu_neg = SCALE * ALPHA * (tl.exp(y) - 1.0)
    res = tl.where(pos, selu_pos, selu_neg)    # [OFT]

    tl.store(out_ptr + s * OF + offs_o, res)


def _next_pow2(n):
    r = 1
    while r < n:
        r <<= 1
    return r


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bmm = nn.Bilinear(in_features, in_features, out_features)

    def forward(self, x):
        x2 = x.contiguous()
        W = self.bmm.weight
        b = self.bmm.bias

        NS, IF = x2.shape
        OF = self.out_features
        dev = x2.device

        out = torch.empty((NS, OF), device=dev, dtype=x2.dtype)

        J_BLK = min(_next_pow2(IF), 32)
        K_BLK = min(_next_pow2(IF), 32)

        grid = (NS,)
        _bilinear_selu_kernel[grid](
            x2, W, b, out,
            NS, IF, OF,
            J_BLK=J_BLK, K_BLK=K_BLK,
            ALPHA=_SELU_ALPHA, SCALE=_SELU_SCALE,
        )
        return out
