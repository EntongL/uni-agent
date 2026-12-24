import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * n
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    c = tl.cumsum(x, axis=0) - 1.0
    tl.store(out_ptr + base + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            n = x.shape[0]
            out = torch.empty_like(x)
            BLOCK_SIZE = triton.next_power_of_2(max(n, 1))
            _cumsum_sub_kernel[(1,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
            return out

        # General N-D case: move the reduction dim to the front so each
        # program handles one contiguous 1-D chunk.
        perm = [self.dim] + [d for d in range(x.dim()) if d != self.dim]
        inv = [0] * x.dim()
        for i, d in enumerate(perm):
            inv[d] = i
        n = x.shape[self.dim]
        x_m = x.permute(perm).contiguous()
        flat = x_m.reshape(-1, n)
        out_flat = torch.empty_like(flat)
        BLOCK_SIZE = triton.next_power_of_2(max(n, 1))
        _cumsum_sub_kernel[(out_flat.shape[0],)](out_flat, out_flat, n, BLOCK_SIZE=BLOCK_SIZE)
        out = out_flat.reshape(x_m.shape).permute(inv).contiguous()
        return out
