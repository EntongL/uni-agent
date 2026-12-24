import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr, A, B, C,
                             BLOCK_C: tl.constexpr):
    # x: (A, B, C), sum over dim 2 (C) -> (A, B)
    # softmax over dim -1 (B), then tril
    # Each program handles one row a of the output (A, B)
    a = tl.program_id(0)
    offs_b = tl.arange(0, 32)
    mask_b = offs_b < B
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    # load (B, C) tile and sum over C
    tile = tl.load(x_ptr + (a * B + offs_b[:, None]) * C + offs_c[None, :],
                   mask=mask_b[:, None] & mask_c[None, :], other=0.0)
    row_sum = tl.sum(tile, axis=1)  # (32,)
    # softmax over B
    row_max = tl.max(row_sum, axis=0)
    exp = tl.exp(row_sum - row_max)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    # tril: keep where col <= row
    y = tl.where(offs_b <= a, y, 0.0)
    tl.store(out_ptr + a * B + offs_b, y, mask=mask_b)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        A, B, C = x.shape
        out = torch.empty((A, B), dtype=x.dtype, device=x.device)
        _sum_softmax_tril_kernel[(A,)](x, out, A, B, C, BLOCK_C=64)
        return out
