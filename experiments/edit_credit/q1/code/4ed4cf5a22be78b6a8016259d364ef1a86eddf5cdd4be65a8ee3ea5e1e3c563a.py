import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(
    X, OUT, SCALAR,
    nf, h, w,
    TILE_HW: tl.constexpr,
):
    """Mean over dim=1 (nf) of X[b, nf, h, w] -> OUT[b, 1, h, w] * scalar.

    Each program handles one batch row b and a flat 1D tile over the (h*w)
    contiguous spatial region. Within a tile, each program loops over all
    nf feature slices and accumulates, then divides by nf and multiplies
    by scalar.
    """
    b = tl.program_id(0)
    tile_i = tl.program_id(1)

    hw_total = h * w
    # flat spatial index for this tile
    offs_tile = tile_i * TILE_HW + tl.arange(0, TILE_HW)
    mask = offs_tile < hw_total

    acc = tl.zeros((TILE_HW,), dtype=tl.float32)
    base = b * nf * hw_total  # X contiguous [B, nf, h, w]
    for f in range(nf):
        ptr = X + base + f * hw_total + offs_tile
        v = tl.load(ptr, mask=mask)
        acc += v.to(tl.float32)
    acc = acc / tl.cast(nf, tl.float32)
    acc = acc * tl.load(SCALAR).to(tl.float32)

    # OUT shape [B, 1, h, w]
    out_ptr = OUT + b * hw_total + offs_tile
    tl.store(out_ptr, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.scalar_tensor = torch.scalar_tensor(1.0)
        self.num_features = num_features

    def forward(self, x):
        B, nf, H, W = x.shape
        hw_total = H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        x_f32 = x.float() if x.dtype != torch.float32 else x
        scalar_dev = self.scalar_tensor.to(device=x.device)

        # choose tile size that divides hw_total when possible
        TILE_HW = 1024
        if hw_total % TILE_HW != 0:
            TILE_HW = 512
            if hw_total % TILE_HW != 0:
                TILE_HW = 256
                if hw_total % TILE_HW != 0:
                    TILE_HW = 128
        n_tile = (hw_total + TILE_HW - 1) // TILE_HW
        grid = (B, n_tile)
        _mean_dim1_kernel[grid](
            x_f32, out, scalar_dev,
            nf, H, W,
            TILE_HW=TILE_HW,
        )
        return out.to(x.dtype)
