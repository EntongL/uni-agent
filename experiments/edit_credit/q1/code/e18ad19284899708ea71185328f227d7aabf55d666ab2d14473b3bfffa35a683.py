import torch
import triton
import triton.language as tl


# Reference operator (reference.py):
#   std_x  = torch.std(x, dim=1, keepdim=True)      # unbiased (ddof=1) per-row std
#   result = torch.addcmul(std_x, std_x, x, value=1)  # = std_x + 1 * std_x * x = std_x + std_x * x
#
# x is [batch, input_size, height, width]; dim=1 (input_size) is contiguous, so a
# row is a contiguous block of height*width elements. We fuse the reduction (std)
# and the elementwise addcmul into Triton kernels with real tl.load / tl.store.


@triton.jit
def _std_reduce_kernel(X, Std,
                       S1, S2, S3,
                       RED,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * S1 * S2 * S3
    n = RED.to(X.dtype.element_ty)

    # Pass 1: mean over dim=1.
    s1 = tl.zeros((), dtype=X.dtype.element_ty)
    for r in range(RED):
        off = r * S2 * S3
        mask = tl.arange(0, BLOCK) < S2 * S3
        x = tl.load(base + off + tl.arange(0, BLOCK), mask=mask)
        s1 += tl.sum(x)
    mean = s1 / n

    # Pass 2: unbiased variance (ddof=1) about the mean, then std.
    s2 = tl.zeros((), dtype=X.dtype.element_ty)
    for r in range(RED):
        off = r * S2 * S3
        mask = tl.arange(0, BLOCK) < S2 * S3
        x = tl.load(base + off + tl.arange(0, BLOCK), mask=mask)
        dx = x - mean
        s2 += tl.sum(dx * dx)
    var = s2 / (n - 1.0)
    std = tl.sqrt(var)
    tl.store(Std + row, std)


@triton.jit
def _apply_kernel(X, Std, Out,
                  S2, S3,
                  RBLOCK: tl.constexpr, CBLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    std = tl.load(Std + r)

    hmask = tl.arange(0, RBLOCK) < S2
    wmask = tl.arange(0, CBLOCK) < S3
    hidx = (c * RBLOCK + tl.arange(0, RBLOCK)) * S3
    widx = tl.arange(0, CBLOCK)
    ptr = X + r * S2 * S3 + hidx[:, None] + widx[None, :]
    mask = hmask[:, None] & wmask[None, :]
    x = tl.load(ptr, mask=mask)
    # addcmul(std_x, std_x, x, value=1) -> std_x + std_x * x
    res = std + std * x
    tl.store(Out + r * S2 * S3 + hidx[:, None] + widx[None, :], res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        batch, input_size, height, width = x.shape
        out = torch.empty_like(x)
        std = torch.empty(batch * input_size, device=x.device, dtype=x.dtype)
        RBLOCK = 64
        CBLOCK = 128
        _std_reduce_kernel[(batch,)](
            x, std, input_size, height, width, input_size,
            BLOCK=RBLOCK,
        )
        _apply_kernel[(batch * input_size, triton.cdiv(width, CBLOCK))](
            x, std, out, height, width,
            RBLOCK=RBLOCK, CBLOCK=CBLOCK,
        )
        return out
