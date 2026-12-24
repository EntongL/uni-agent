import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     M, N, P,
                     BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_p = tl.program_id(1)

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = tl.arange(0, BLOCK_N)
    mask_p = offs_p < P

    x_base = X + (pid_m * N + offs_n[:, None]) * P + offs_p[None, :]
    mask = mask_p[None, :]

    x = tl.load(x_base, mask=mask, other=float('-inf'))
    mx = tl.max(x, axis=0)
    res = tl.log2(mx)

    out_ptrs = OUT + pid_m * P + offs_p
    tl.store(out_ptrs, res, mask=mask_p)


def _launch(x, out):
    M, N, P = x.shape
    BLOCK_N = triton.next_power_of_2(N)
    BLOCK_P = 256
    grid = (M, triton.cdiv(P, BLOCK_P))
    _max_log2_kernel[grid](x, out, M, N, P,
                           BLOCK_N=BLOCK_N, BLOCK_P=BLOCK_P)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1, x.shape[2]), dtype=x.dtype, device=x.device)
        _launch(x, out)
        return out
