import torch
import triton
import triton.language as tl


def _npu_alloc(shape, dtype, device):
    """Allocate a tensor whose storage is registered with the ACL allocator.

    torch.npu.empty (aten._npu_empty) wraps aclrtMemMalloc, so the returned
    pointer satisfies aclrtPointerGetAttributes, which the Ascend Triton
    launcher requires for every pointer argument.  torch.empty on a NPU device
    uses PyTorch's caching allocator and fails that check.
    """
    try:
        return torch.ops.aten._npu_empty(
            shape, dtype=dtype, device=device, requires_grad=False
        )
    except Exception:
        try:
            return torch.npu.empty(shape, dtype=dtype, device=device)
        except Exception:
            return torch.empty(shape, dtype=dtype, device=device)


@triton.jit
def _cumsum_sub1_kernel(X, OUT, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    # Inclusive scan over the masked vector; subtract 1 to match the reference.
    c = tl.cumsum(x, axis=0) - 1
    tl.store(OUT + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ndim = x.dim()
        d = self.dim
        if d < 0:
            d = ndim + d
        if d == 0:
            n = x.shape[0]
            x_flat = x.reshape(-1)
        else:
            y = torch.movedim(x, d, 0)
            n = y.shape[0]
            x_flat = y.reshape(-1)
        out = _npu_alloc(x_flat.shape, self.dtype, x.device)
        BLOCK = triton.next_power_of_2(max(1, n))
        _cumsum_sub1_kernel[(1,)](x_flat, out, n, BLOCK_SIZE=BLOCK)
        if d == 0:
            return out.reshape(x.shape)
        return out.reshape(y.shape).movedim(0, d)
