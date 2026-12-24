import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel(
    X, OUT,
    M,            # B*C (row count)
    L,            # input length
    Lout,         # output length
    CS, CL,       # row stride, col stride of X
    CO,           # out col stride
    K, S, PAD,
    BLOCK_L: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)
    l0 = pid_l * BLOCK_L
    offs_l = l0 + tl.arange(0, BLOCK_L)          # [BL] out-col local
    rowoff = pid_m * CS + (l0 - PAD) * CL        # [BL] base input offset for j=0

    valid_out = offs_l < Lout                    # [BL]

    # out col o -> window center c = S*o + PAD - K//2 ; window j -> c + j - K//2 = S*o + j - K
    # per (out col, kernel j) validity of input col S*o + j - K
    off_jk = S * offs_l[:, None] + (tl.arange(0, K) - K)[None, :]   # [BL, K]
    gv = (off_jk >= 0) & (off_jk < L)
    gv = tl.where(valid_out[:, None], gv, False)
    ncnt = tl.sum(gv.to(X.dtype.element_ty), 1)                        # [BL]
    cptrs = X + rowoff[:, None] + (S * offs_l + tl.arange(0, K))[None, :] * CL
    v = tl.load(cptrs, mask=gv, other=0.0)
    v = tl.rsqrt(tl.abs(v) + 1e-5)
    ssum = tl.sum(v, 1)
    outv = ssum / ncnt
    tl.store(OUT + pid_m * CO + offs_l, outv, mask=valid_out)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        M = B * C
        K = self.kernel_size
        S = self.stride
        PAD = self.padding
        Lout = (L + 2 * PAD - K) // S + 1
        out = torch.empty((B, C, Lout), device=x.device, dtype=x.dtype)
        BLK = 64
        grid = (M, triton.cdiv(Lout, BLK))
        _rsqrt_avgpool1d_kernel[grid](
            x, out,
            M, L, Lout,
            x.stride(0), x.stride(1),
            out.stride(1),
            K, S, PAD,
            BLOCK_L=BLK,
        )
        return out


def get_inputs():
    return [torch.randn(128, 32, 128)]


def get_init_inputs():
    return [3, 2, 1]
