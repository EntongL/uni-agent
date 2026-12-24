import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator reproduced from reference Model.forward:
#   x = torch.all(x, dim=1, keepdim=True)   # reduce channel dim=1 with logical AND of (elem != 0)
#   x = self.identity(x)                    # nn.Identity, no-op
# Input x: (B, C, H, W) contiguous float. Output: (B, 1, H, W) bool.
#   out[b, 0, h, w] = all over c of (x[b, c, h, w] != 0)
# When C == 1 this collapses to the elementwise nonzero of x[b,0,h,w].


@triton.jit
def _torch_all_dim1_kernel(
    x_ptr,                 # *fp input  (B, C, H, W) contiguous
    out_ptr,               # *i1  out    (B, 1, H, W) contiguous
    C, HW, W,              # ints: C=reduce dim, HW=H*W, W
    TOTAL_OUT,             # B*H*W  (flattened output length)
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)        # index into flattened out (B*HW)
    valid = offs < TOTAL_OUT

    # Decompose flat out index e (= b*HW + h*W + w) back into (b, h, w).
    HWi = tl.cast(HW, tl.int64)
    e64 = tl.cast(offs, tl.int64)
    b = e64 // HWi
    hw = e64 % HWi
    wi = tl.cast(W, tl.int64)
    h = hw // wi
    w = hw % wi
    # input element (b, c, h, w) contiguous addr = b*C*HW + c*HW + h*W + w
    base = (b * C + 0) * HWi + h * wi + w         # c term added in loop below

    all_true = tl.full((TILE,), 1, tl.int1)       # start all-True, AND across c
    for c in tl.range(0, C):
        addr = base + (tl.cast(c, tl.int64) * HWi)
        xv = tl.load(x_ptr + addr, mask=valid, other=0.0)
        all_true = all_true & (xv != 0)           # logical reduce over dim=1

    tl.store(out_ptr + offs, all_true.to(tl.int8), mask=valid)


def _tile_for(total_out, target_grid):
    # smallest power-of-2 tile >= ceil(total_out / target_grid), so grid <= target_grid
    need = (total_out + target_grid - 1) // target_grid
    bl = max(int(need).bit_length(), 4)           # keep tile >= 16 for vectorization
    return 1 << bl


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)
        self._input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
        HW = H * W
        total_out = B * HW
        out = torch.empty((B, 1, H, W), device=x.device, dtype=torch.bool)

        TILE = _tile_for(total_out, target_grid=4096)
        grid = (total_out + TILE - 1) // TILE
        _torch_all_dim1_kernel[(grid,)](x, out, C, HW, W, total_out, TILE=TILE)
        return out
