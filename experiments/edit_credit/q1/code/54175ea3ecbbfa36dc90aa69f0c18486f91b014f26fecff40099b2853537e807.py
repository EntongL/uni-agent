import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_bias_dot_kernel(Xp, Wp, Bp, Op,
                          K: tl.constexpr, BLK: tl.constexpr):
    # single program; full 1D vector of length K (multiple of BLK)
    offs = tl.arange(0, BLK)
    acc = tl.zeros([BLK], dtype=Xp.dtype.element_ty)
    for start in tl.range(0, K, BLK):
        c = start + offs
        x = tl.load(Xp + c)
        w = tl.load(Wp + c)
        s = tl.where(w > 0, 1.0, tl.where(w < 0, -1.0, 0.0)).to(x.dtype)
        acc += x * s
    dot = tl.sum(acc)
    # out[i] = dot + sign(bias[i])
    for start in tl.range(0, K, BLK):
        i = start + offs
        b = tl.load(Bp + i)
        sb = tl.where(b > 0, 1.0, tl.where(b < 0, -1.0, 0.0)).to(Op.dtype.element_ty)
        tl.store(Op + i, dot + sb)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )

    def forward(self, x):
        K = x.shape[0]
        out = torch.empty_like(x)
        BLK = triton.next_power_of_2(K)
        _sign_bias_dot_kernel[(1,)](x, self.param_dict["weight"],
                                    self.param_dict["bias"], out,
                                    K=K, BLK=BLK)
        return out
