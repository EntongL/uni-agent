import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(
    X_ptr, Y_ptr,
    BLOCK: tl.constexpr,
):
    """ceil(x) then torch.split(x, sec, dim=1) then torch.cat(..., dim=1).

    Splitting x along dim1 into contiguous sections and re-concatenating those
    same sections along dim1 in their original order is the identity
    permutation, so the result equals ceil(x) with shape (M, K, N, C).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    xv = tl.load(X_ptr + offs)
    tl.store(Y_ptr + offs, tl.ceil(xv))


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x4 = x.contiguous()
        y = torch.empty_like(x4)
        total = x4.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _ceil_split_cat_kernel[grid](x4, y, BLOCK=BLOCK)
        return y


def get_inputs():
    return [torch.randn(16, 128, 32, 32)]


def get_init_inputs():
    return [32, 1]
