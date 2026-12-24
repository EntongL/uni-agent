import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     S, C, D,
                     BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_c = tl.arange(0, BLOCK_C)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    x_base = X + (pid_s * C + offs_c[:, None]) * D + offs_d[None, :]
    mask = mask_d[None, :]

    x = tl.load(x_base, mask=mask, other=float('-inf'))
    mx = tl.max(x, axis=0)
    res = tl.log2(mx)

    out_ptrs = OUT + pid_s * D + offs_d
    tl.store(out_ptrs, res, mask=mask_d)


def _launch(x, out):
    S, C, H, D = x.shape
    BLOCK_C = triton.next_power_of_2(C)
    BLOCK_D = 256
    grid = (S, triton.cdiv(D, BLOCK_D))
    _max_log2_kernel[grid](x, out, S, C, D,
                           BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        S, C, H, D = x.shape
        out = torch.empty((S, 1, H, D), dtype=x.dtype, device=x.device)
        _launch(x, out)
        return out
