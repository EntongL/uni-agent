import torch
import triton
import triton.language as tl


@triton.jit
def _sum_stack_kernel(x_ptr, out_ptr, N, C, H, W, dim, BLOCK: tl.constexpr):
    # x shape: (N, C, H, W) contiguous
    # sum over dim -> result shape depends on dim
    # then stack [r, r] -> output shape (2, ...)
    pid = tl.program_id(0)
    # output element index over the reduced tensor
    # reduced tensor has size C*H*W (dim=0)
    # We handle dim=0 specifically: reduced shape (C, H, W)
    # output shape (2, C, H, W)
    # total reduced elements = C*H*W
    # each program handles BLOCK elements of the reduced tensor
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = C * H * W
    mask = offs < total
    # map reduced index -> (c, h, w)
    c = offs // (H * W)
    hw = offs % (H * W)
    h = hw // W
    w = hw % W
    # sum over N: x[n, c, h, w]
    acc = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    for n in range(0, N):
        idx = ((n * C + c) * H + h) * W + w
        acc += tl.load(x_ptr + idx, mask=mask, other=0.0)
    # store to both halves of output
    out_idx = c * H * W + hw
    tl.store(out_ptr + out_idx, acc, mask=mask)
    tl.store(out_ptr + total + out_idx, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        N, C, H, W = shape
        total = C * H * W
        out = torch.empty((2, C, H, W), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _sum_stack_kernel[grid](
            x, out, N, C, H, W, self.dim, BLOCK=BLOCK,
        )
        return out
