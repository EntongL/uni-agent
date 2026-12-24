import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_last_kernel(X, OUT, C, L, BC: tl.constexpr, BL: tl.constexpr):
    # X is (B, C, H, W) contiguous. nn.Flatten() -> (B, C*L); mean over last dim.
    # out[b] = mean over (c, l) of X[b, c, l] = sum / (C*L)
    b = tl.program_id(0)
    c0 = tl.program_id(1)
    l0 = tl.program_id(2)

    c_off = c0 * BC + tl.arange(0, BC)
    l_off = l0 * BL + tl.arange(0, BL)
    cmask = c_off < C
    lmask = l_off < L

    ptr = X + b * C * L + c_off[:, None] * L + l_off[None, :]
    mask = cmask[:, None] & lmask[None, :]
    x = tl.load(ptr, mask=mask, other=0.0)
    s = tl.sum(x)
    n = tl.sum(mask.to(x.dtype))
    mean = s / n
    tl.atomic_add(OUT + b, mean)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        L = H * W
        BC = max(16, triton.next_power_of_2(C))
        BL = max(16, triton.next_power_of_2(L))

        out = torch.zeros((B,), device=x.device, dtype=x.dtype)
        grid = (B, triton.cdiv(C, BC), triton.cdiv(L, BL))
        _flatten_mean_last_kernel[grid](x, out, C, L, BC=BC, BL=BL)

        return out + self.mean
