import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(
    Xp, Op,
    N, C, H, W,
    PV,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    Ho = H + 4
    Wo = W + 4

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    h_valid = h < Ho
    w_valid = w < Wo
    omask = h_valid[:, None] & w_valid[None, :]

    in_h = h - 2
    in_w = w - 2

    hmask = (in_h >= 0) & (in_h < H)
    wmask = (in_w >= 0) & (in_w < W)
    inmask = hmask[:, None] & wmask[None, :]

    n_in = N - 1 - (pid_bc // C)
    c_in = C - 1 - (pid_bc % C)

    xrow = Xp + (n_in * C + c_in) * H * W + in_h[:, None] * W + in_w[None, :]
    val = tl.load(xrow, mask=inmask, other=PV.to(Xp.dtype.element_ty))
    val = tl.where(inmask, val, PV.to(Xp.dtype.element_ty))

    orow = Op + pid_bc * Ho * Wo + h[:, None] * Wo + w[None, :]
    tl.store(orow, val, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((N, C, H + 4, W + 4), device=x.device, dtype=x.dtype)
        PV = float(self.padding_value)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (triton.cdiv(H + 4, BLOCK_H), triton.cdiv(W + 4, BLOCK_W), N * C)
        _padflip_kernel[grid](
            x, out, N, C, H, W, PV,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
