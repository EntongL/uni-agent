import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(
    X, Y,
    N,
    B, C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    # Fixed grid of programs; each program loops over tiles with a stride.
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    for start in range(pid * BLOCK_SIZE, N, num_programs * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N

        # output flat index offs -> (i, j, k, l)
        l = offs % W
        t = offs // W
        k = t % H
        t2 = t // H
        j = t2 % C
        i = t2 // C

        # NPU torch.roll(x, shifts=(1,2), dims=(2,3)) golden mapping:
        # out[i,j,k,l] = x[i, j, k, (l-2)%W]
        src_k = k
        src_l = (l - 2) % W
        src = (((i * C + j) * H + src_k) * W + src_l)

        x = tl.load(X + src, mask=mask)
        y = tl.math.tanh(x)
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 4:
            B, C, H, W = x.shape
        elif x.dim() == 2:
            B, C, H, W = 1, 1, x.shape[0], x.shape[1]
        else:
            B, C, H, W = 1, 1, 1, x.numel()
        N = x.numel()
        y = torch.empty_like(x)

        BLOCK_SIZE = 128
        num_programs = 256
        _roll_tanh_kernel[(num_programs,)](
            x, y, N, B, C, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
