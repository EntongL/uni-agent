import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(Xp, Op, M, N, repeat_times,
                                   BLOCK_N: tl.constexpr):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    base_r = r // repeat_times
    offs_n = pid_c * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    src = Xp + base_r * N + offs_n
    x = tl.load(src, mask=mask)
    x = tl.maximum(x, 0.0)
    dst = Op + r * N + offs_n
    tl.store(dst, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = int(repeat_times)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        rt = self.repeat_times
        outM = M * rt
        out = torch.empty((outM, N), dtype=x.dtype, device=x.device)
        if outM * N > 0:
            BLOCK_N = min(triton.next_power_of_2(N), 1024)
            _repeat_interleave_relu_kernel[(outM, triton.cdiv(N, BLOCK_N))](
                x, out, M, N, rt, BLOCK_N=BLOCK_N)
        return out
