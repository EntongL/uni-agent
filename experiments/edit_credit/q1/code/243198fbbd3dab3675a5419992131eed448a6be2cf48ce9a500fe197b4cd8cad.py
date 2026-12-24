import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_acos_kernel(
    X_ptr, SUB_ptr, OUT_ptr,
    C, HW, COS_MIN, COS_MAX,
    TILE_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * TILE_BLOCK
    offs = block_start + tl.arange(0, TILE_BLOCK)

    # shape (N, C, H, W) row-major flattened. channel c = (idx // HW) % C
    idx_c_hw = offs // HW          # = n*C + c
    c = idx_c_hw % C

    # load sub_value[c]
    sub = tl.load(SUB_ptr + c)

    x = tl.load(X_ptr + offs)
    y = x - sub
    y = tl.maximum(y, COS_MIN)
    y = tl.minimum(y, COS_MAX)
    y = tl.acos(y)
    tl.store(OUT_ptr + offs, y)


class ModelNew(nn.Module):
    def __init__(self, sub_value_shape, acos_min, acos_max):
        super().__init__()
        self.sub_value = nn.Parameter(torch.randn(sub_value_shape))
        self.acos_min = acos_min
        self.acos_max = acos_max
        self._C_init = sub_value_shape[0]

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        # Expect (N, C, H, W); support general leading dims with trailing H,W and channel axis at dim 1
        C = self._C_init
        # Determine H*W as product of dims after channel
        # For reference shape (N, C, H, W): HW = H*W = prod(shp[2:])
        HW = 1
        for d in shp[2:]:
            HW = HW * d
        total = x.numel()

        sub_flat = self.sub_value.reshape(-1)  # length C (shape (C,1,1) -> C)

        out = torch.empty_like(x)

        # choose tile block size
        TILE_BLOCK = 1024
        # grid loops: launch enough programs to cover total with loop tiles
        # Use fixed approach: grid = cdiv(total, TILE_BLOCK) but cap and loop
        # We'll launch grid programs each handling one tile (no inner loop needed if grid covers all)
        grid = (triton.cdiv(total, TILE_BLOCK),)
        _sub_clamp_acos_kernel[grid](
            x, sub_flat, out,
            C, HW, float(self.acos_min), float(self.acos_max),
            TILE_BLOCK=TILE_BLOCK,
        )
        return out
