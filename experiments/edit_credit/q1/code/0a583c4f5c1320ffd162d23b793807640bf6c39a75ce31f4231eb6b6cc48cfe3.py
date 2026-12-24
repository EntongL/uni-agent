import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(x_ptr, out_ptr, numel,
                      M, N,  # row stride N = numel-1, col count M = numel-1
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)  # relu(x)

    # tril with k=1 on flattened (numel-1) x (numel-1) square: keep row >= col-1
    row = offs // N
    col = offs - row * N
    keep = row >= col - 1
    x = tl.where(keep, x, 0.0)

    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_c = x.contiguous()
        numel = x_c.numel()
        out = torch.empty_like(x_c)

        # row stride and col count
        N = numel - 1
        M = numel - 1

        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _relu_tril_kernel[grid](x_c, out, numel, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
