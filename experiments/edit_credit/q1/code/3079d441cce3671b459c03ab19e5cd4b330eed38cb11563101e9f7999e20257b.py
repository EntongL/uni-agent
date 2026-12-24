import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, N, BLOCK: tl.constexpr):
    # single program: load all elements, add scalar, sort, store
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # scalar is passed via X offset trick: use a separate scalar buffer
    # Instead we pass scalar as a pointer
    # (handled by caller passing scalar tensor)
    # For simplicity, scalar added in caller via a second pointer
    # We'll do the add inside using a Scalar pointer
    # (see _add_sort_kernel2)
    # sort ascending
    x = tl.sort(x)
    tl.store(Out + offs, x, mask=mask)


@triton.jit
def _add_sort_kernel2(X, Scalar, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    scalar = tl.load(Scalar)
    x = tl.load(X + offs, mask=mask, other=0.0) + scalar
    x = tl.sort(x)
    tl.store(Out + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        # choose block size as power of 2 >= n
        block = 16
        while block < n:
            block *= 2
        scalar_tensor = torch.tensor([self.scalar], dtype=x.dtype, device=x.device)
        _add_sort_kernel2[(1,)](x, scalar_tensor, out, n, BLOCK=block)
        return out
