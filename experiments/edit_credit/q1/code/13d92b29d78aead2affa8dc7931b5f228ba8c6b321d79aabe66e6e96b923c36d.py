import torch
import triton
import triton.language as tl


@triton.jit
def _neg_isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # Apply torch.neg exactly: neg(x) = -x. IEEE-754 negation preserves every
    # value's NaN-ness and sign-bit semantics, so neg(x) is NaN iff x is NaN.
    negx = -x
    # Apply torch.isnan exactly on the negated value: NaN compares false to
    # itself, so (negx != negx) reproduces isnan(negx) for every float32 value.
    y = (negx != negx)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        xc = x.contiguous()
        n = xc.numel()
        if n == 0:
            return torch.empty(xc.shape, dtype=torch.bool, device=xc.device)
        out = torch.empty(xc.shape, dtype=torch.bool, device=xc.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _neg_isnan_kernel[grid](xc, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
