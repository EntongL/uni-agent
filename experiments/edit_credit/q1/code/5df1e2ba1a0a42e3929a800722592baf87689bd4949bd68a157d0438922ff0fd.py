import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fwd_kernel(X, Out,
                    H,                        # H = half width (last_dim // 2)
                    BLOCK_H: tl.constexpr):
    pid_r = tl.program_id(0)
    hk = tl.arange(0, BLOCK_H)
    hkf = hk[None, :]

    base_a = X + pid_r * (2 * H) + hkf        # first half of the row
    base_b = base_a + H                       # second half of the row

    x_a = tl.load(base_a)
    x_b = tl.load(base_b)

    # full sigmoid(x): s = sigmoid(x)
    s_a = tl.sigmoid(x_a)
    s_b = tl.sigmoid(x_b)

    # nn.GLU default dim=-1: chunk(2) -> x1 * sigmoid(x2), x1=first half, x2=second half
    res = s_a * tl.sigmoid(s_b)

    tl.store(Out + pid_r * H + hkf, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        last_dim = x.shape[-1]
        Hh = last_dim // 2
        flat = x.reshape(-1, last_dim)
        OUT_R = flat.shape[0]
        out = torch.empty((OUT_R, Hh), dtype=x.dtype, device=x.device)

        _glu_fwd_kernel[(OUT_R,)](flat, out, Hh, BLOCK_H=Hh)
        return out.reshape(x.shape[:-1] + (Hh,))


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
