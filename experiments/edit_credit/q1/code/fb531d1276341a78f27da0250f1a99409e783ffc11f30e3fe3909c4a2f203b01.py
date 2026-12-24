import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     S, C, H, D,
                     BLOCK_D: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_c = tl.arange(0, BLOCK_C)
    mask_d = offs_d < D

    # base pointer for element (s, c, h, d): c*H*D + d  within fixed (s,h)
    base = X + pid_s * C * H * D + pid_h * D

    acc = tl.full((BLOCK_D,), float('-inf'), dtype=X.dtype.element_ty)
    for c0 in tl.range(0, C, BLOCK_C):
        cc = c0 + offs_c
        # offsets relative to base: cc*H*D + offs_d
        offs = cc[:, None] * H * D + offs_d[None, :]
        mask = mask_d[None, :]
        x = tl.load(base + offs, mask=mask, other=float('-inf'))
        acc = tl.maximum(acc, tl.max(x, axis=0))

    res = tl.log2(acc)
    out_ptrs = OUT + pid_s * H * D + pid_h * D + offs_d
    tl.store(out_ptrs, res, mask=mask_d)


def _launch(x, out):
    S, C, H, D = x.shape
    BLOCK_D = 128
    BLOCK_C = 16
    grid = (S, H, triton.cdiv(D, BLOCK_D))
    _max_log2_kernel[grid](x, out, S, C, H, D,
                           BLOCK_D=BLOCK_D, BLOCK_C=BLOCK_C)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        S, C, H, D = x.shape
        out = torch.empty((S, 1, H, D), dtype=x.dtype, device=x.device)
        _launch(x, out)
        return out
