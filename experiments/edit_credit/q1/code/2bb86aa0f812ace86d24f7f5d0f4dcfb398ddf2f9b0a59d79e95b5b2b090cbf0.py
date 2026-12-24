import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride,
    diagonal,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    src = offs - stride
    valid = (src >= 0) & (src < N)
    keep = mask & valid & ((src - offs) >= diagonal)
    vals = tl.load(x_ptr + src, mask=keep, other=0.0)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[-1]
        M = x.numel()
        BLOCK = triton.next_power_of_2(max(N, 1))
        grid = (triton.cdiv(M, BLOCK),)
        _triu_roll_kernel[grid](
            x,
            out,
            M,
            N,
            self.stride,
            self.diagonal,
            BLOCK=BLOCK,
        )
        return out
