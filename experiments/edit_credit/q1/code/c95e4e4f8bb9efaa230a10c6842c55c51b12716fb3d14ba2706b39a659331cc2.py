import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, OUT,
                       L, OLC, NC, ncb,
                       CPOW: tl.constexpr,
                       LBLK: tl.constexpr):
    r = tl.program_id(0)
    row = r // LBLK
    cb = r % LBLK
    offs_c = tl.arange(0, CPOW)
    offs_o = cb * LBLK + tl.arange(0, LBLK)
    offs_x = offs_o - 2
    cm = offs_c < CPOW
    rv = row < NC
    xm = rv & (offs_x >= 0) & (offs_x < L)
    xb = tl.load(X + row * L + offs_c[:, None] * L + offs_x[None, :],
                 mask=xm[None, :], other=0.0)
    val = tl.maximum(xb, 0.0)
    om = rv & (offs_o < OLC)
    tl.store(OUT + row * OLC + offs_c[:, None] * OLC + offs_o[None, :],
             val, mask=om[None, :] & cm[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        OLC = L + 4
        out = x.new_zeros((B, C, OLC))
        CPOW = triton.next_power_of_2(C)
        X2 = x.view(B * C, L)
        O2 = out.view(B * C, OLC)
        LBLK = triton.next_power_of_2(OLC)
        NC = B * C
        ncb = triton.cdiv(OLC, LBLK)
        grid = (NC * ncb,)
        _relu_pad1d_kernel[(grid,)](
            X2, O2,
            L, OLC, NC, ncb,
            CPOW=CPOW,
            LBLK=LBLK,
        )
        return out


def get_inputs():
    x = torch.randn(16, 3, 256)
    return [x]


def get_init_inputs():
    return [3]
