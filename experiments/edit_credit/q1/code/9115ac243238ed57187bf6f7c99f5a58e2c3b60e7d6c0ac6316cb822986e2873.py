import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, M, N, shift_m, shift_n, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # torch.roll(x, shifts=(shift_m, shift_n), dims=(0, 1)):  out[o] = x[(o - shift) % size]
    # (negative shifts handled by the modular wrap-around)
    src_m = (offs_m - shift_m) % M
    src_n = (offs_n - shift_n) % N

    ptrs = X + src_m[:, None] * N + src_n[None, :]
    x = tl.load(ptrs)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], x.to(Y.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        shift = self.shift
        if isinstance(shift, (list, tuple)):
            sm, sn = int(shift[0]), int(shift[1])
        else:
            try:
                sm, sn = int(shift[0]), int(shift[1])
            except (TypeError, IndexError):
                sm, sn = int(shift), 0

        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _roll_kernel[grid](x, out, M, N, sm, sn, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
