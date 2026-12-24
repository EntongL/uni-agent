import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator contract (reference.py):
#   x : (B, 1, H, W) float32, reduced dim (index 1) has size exactly 1
#   y = torch.all(x, dim=1, keepdim=True)   # all over a size-1 dim == elementwise truthiness
#   y = nn.Identity(y)                       # no-op
#   return y            # (B, 1, H, W) torch.bool,  y[b,0,h,w] = (x[b,0,h,w] != 0)
#
# Because the reduced dim has size 1, the (B,1,H,W) input and the (B,1,H,W) output share an
# identical contiguous flat memory layout.  The whole op is one elementwise pass over the flat
# fp32 stream, emitting a bool (uint8-byte) tensor of the same flat length.
# Exactly one Triton kernel and one launch; no host-side reduction, no Identity call.


@triton.jit
def _all_dim1_truthiness(
    xf_ptr,        # *fp32 : flat contiguous input,  length N
    ob_ptr,        # *u8   : flat contiguous bool-out bytes, length N
    N_i32,         # flat element count (host int, widened below to int64 for addressing)
    BLK: tl.constexpr,
):
    N64 = N_i32.to(tl.int64)
    base = tl.program_id(0).to(tl.int64) * BLK
    offs = base + tl.arange(0, BLK).to(tl.int64)
    mask = offs < N64
    vals = tl.load(xf_ptr + offs, mask=mask, other=0.0)
    res = (vals != 0.0)
    tl.store(ob_ptr + offs, res.to(tl.uint8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)
        self._input_dim = int(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf32 = x.reshape(-1)                       # contiguous flat fp32 view of (B,1,H,W)
        if not xf32.is_contiguous():
            xf32 = xf32.contiguous()
        out_shape = tuple(x.shape)                 # keepdim: same rank & extents as input
        N = int(xf32.numel())

        ob = torch.empty((N,), dtype=torch.uint8, device=x.device)
        BLK = 4096
        _all_dim1_truthiness[(triton.cdiv(N, BLK),)](xf32, ob, N, BLK=BLK)

        return ob.view(torch.bool).view(out_shape)
