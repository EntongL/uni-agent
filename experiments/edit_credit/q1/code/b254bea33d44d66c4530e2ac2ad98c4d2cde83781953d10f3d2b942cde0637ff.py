import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X, Out,
                     N, H,
                     BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    off_h = tl.arange(0, BLOCK_SIZE)
    mask = off_h < H

    # x[..., n, 0:H]  -> gate (a)
    xg = tl.load(X + pid_n * (2 * N) + off_h, mask=mask, other=0.0)
    # x[..., n, H:2H] -> value (b)
    xv = tl.load(X + pid_n * (2 * N) + H + off_h, mask=mask, other=0.0)

    # s = SiLU(x) applied elementwise to the whole tensor
    sg = xg * tl.sigmoid(xg)          # silu of gate half
    sv = xv * tl.sigmoid(xv)          # silu of value half

    # GLU(a, b) = a * sigmoid(b)  where a = silu(x[:H]), b = silu(x[H:])
    res = sg * tl.sigmoid(sv)
    tl.store(Out + pid_n * N + off_h, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        in_features = orig_shape[-1]
        N = in_features // 2
        B = x.numel() // in_features
        x2d = x.reshape(B, in_features)

        out = torch.empty((B, N), device=x.device, dtype=x.dtype)

        H = N
        BLOCK_SIZE = triton.next_power_of_2(H)
        grid = (B,)
        _silu_glu_kernel[grid](x2d, out, N, H, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(orig_shape[:-1] + (N,))
