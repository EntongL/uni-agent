import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sigmoid_kernel(
    x_ptr, out_ptr,
    M, N,
    pad_left, pad_right,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = N + pad_left + pad_right
    total = M * cols

    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, total, nprog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        r = idx // cols
        c = idx % cols
        # source column in input
        sc = c - pad_left
        valid = mask & (sc >= 0) & (sc < N)
        src = r * N + sc
        val = tl.load(x_ptr + src, mask=valid, other=0.0)
        out = tl.sigmoid(val)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, pad_width: tuple):
        super().__init__()
        self.pad_left = pad_width[0]
        self.pad_right = pad_width[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        pad_left = self.pad_left
        pad_right = self.pad_right
        cols = N + pad_left + pad_right
        out = torch.empty((M, cols), device=x.device, dtype=x.dtype)
        total = M * cols
        BLOCK = 1024
        grid = (256,)
        _pad_sigmoid_kernel[grid](
            x, out, M, N, pad_left, pad_right,
            BLOCK=BLOCK,
        )
        return out
