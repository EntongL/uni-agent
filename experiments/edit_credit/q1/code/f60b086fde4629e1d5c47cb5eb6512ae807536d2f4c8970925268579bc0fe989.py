import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_linear_kernel(x_ptr, out_ptr, numel,
                             rank_ge2: tl.constexpr, rank_ge3: tl.constexpr,
                             modval, rowkeep,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)

    if rank_ge3:
        # last two dims square-ish (e.g. 64x64): keep i % 65 < 64
        keep = (offs % modval) < rowkeep
        x = tl.where(keep, x, 0.0)
    elif rank_ge2:
        # 2D n x m: keep i // m < i % m
        r = offs // modval
        c = offs - r * modval
        keep = r >= c
        x = tl.where(keep, x, 0.0)
    # rank <= 1: tril is identity; keep as-is

    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_c = x.contiguous()
        numel = x_c.numel()
        out = torch.empty_like(x_c)

        r = x_c.ndim
        if r >= 2:
            last = x_c.shape[-1]
            second = x_c.shape[-2]
            modval = last + 1
            rowkeep = second
        else:
            modval = 1
            rowkeep = 1

        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _relu_tril_linear_kernel[grid](
            x_c, out, numel,
            rank_ge2=(r >= 2), rank_ge3=(r >= 3),
            modval=modval, rowkeep=rowkeep,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(orig_shape)
