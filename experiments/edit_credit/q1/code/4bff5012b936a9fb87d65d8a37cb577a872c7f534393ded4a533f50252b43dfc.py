import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_gelu_kernel(Xp, Op,
                         L, Cin, Cinout,
                         BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_N: tl.constexpr):
    # Xp: (M, Cin, L) contiguous. Op: (M, Cin, Cinout) contiguous.
    # We loop over M in tiles of BLOCK_M to stay in a 2D-register friendly shape.
    # Each program handles a tile of (BLOCK_C channels, BLOCK_N output-n) for one m.
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = tl.program_id(2)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_nout = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    cmask = offs_c < Cin
    nmask = offs_nout < Cinout

    in_n0 = 2 * offs_nout
    in_n1 = 2 * offs_nout + 1

    plane = Cin * L

    # 3D addressing: m*plane + c*L + n
    rowc = m * plane + offs_c[:, None] * L
    omask = cmask[:, None] & nmask[None, :]

    x0 = tl.load(Xp + rowc + in_n0[None, :], mask=omask, other=0.0)
    x1 = tl.load(Xp + rowc + in_n1[None, :], mask=omask, other=0.0)

    avg = (x0 + x1) * 0.5

    sqrt2 = 1.4142135623730951
    erf_x = tl.math.erf(avg / sqrt2)
    gelu = 0.5 * avg * (1.0 + erf_x)

    orowc = m * (Cin * Cinout) + offs_c[:, None] * Cinout
    tl.store(Op + orowc + offs_nout[None, :], gelu, mask=omask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, Cin, L = x.shape
        Cinout = L // 2
        xc = x.contiguous()
        out = torch.empty((M, Cin, Cinout), device=x.device, dtype=x.dtype)

        BLOCK_C = 32
        BLOCK_N = 32
        grid = (triton.cdiv(Cin, BLOCK_C), triton.cdiv(Cinout, BLOCK_N), M)
        _avgpool_gelu_kernel[grid](xc, out, L, Cin, Cinout,
                                   BLOCK_M=1, BLOCK_C=BLOCK_C, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    return [torch.randn(1, 64, 1024)]


def get_init_inputs():
    return []
