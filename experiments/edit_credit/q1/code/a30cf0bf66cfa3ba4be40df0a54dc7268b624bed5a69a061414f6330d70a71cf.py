import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(
    x_ptr, e_ptr, flag_ptr,
    x_numel, e_numel,
    BLOCK_X: tl.constexpr,
    BLOCK_E: tl.constexpr,
    NUM_E_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0)
    x_base = pid * BLOCK_X

    # load a tile of x values (1-D)
    x_off = x_base + tl.arange(0, BLOCK_X)
    x_mask = x_off < x_numel
    xv = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)

    # xv shape (BLOCK_X,)
    # For each x value, check membership across all elements.
    # Loop over element blocks to bound register usage.
    found = tl.zeros((BLOCK_X,), dtype=tl.int1)

    e_base = 0
    for _e in tl.static_range(NUM_E_BLOCKS):
        e_off = e_base + tl.arange(0, BLOCK_E)
        e_mask = e_off < e_numel
        ev = tl.load(e_ptr + e_off, mask=e_mask, other=0.0)  # (BLOCK_E,)
        # broadcast compare: (BLOCK_X, 1) vs (1, BLOCK_E)
        cmp = (xv[:, None] == ev[None, :])  # (BLOCK_X, BLOCK_E)
        row_any = tl.max(cmp.to(tl.int32), axis=1)  # (BLOCK_X,)
        found = found | (row_any.to(tl.int1))
        e_base += BLOCK_E

    tile_any = tl.max(found.to(tl.int32), axis=0)  # scalar int32 0/1
    # atomic OR into global flag
    tl.atomic_max(flag_ptr, tile_any)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()

    def forward(self, x, elements):
        x2 = x.reshape(-1)
        e2 = elements.reshape(-1)
        x_numel = x2.numel()
        e_numel = e2.numel()

        flag = torch.zeros(1, dtype=torch.int32, device=x.device)

        BLOCK_X = 128
        BLOCK_E = 128
        NUM_E_BLOCKS = triton.cdiv(e_numel, BLOCK_E)

        grid = (triton.cdiv(x_numel, BLOCK_X),)
        _isin_any_kernel[grid](
            x2, e2, flag,
            x_numel, e_numel,
            BLOCK_X=BLOCK_X,
            BLOCK_E=BLOCK_E,
            NUM_E_BLOCKS=NUM_E_BLOCKS,
        )
        result = flag.to(torch.bool)
        # torch.any(torch.isin(...)) returns a 0-dim bool tensor
        return result.reshape(())


if __name__ == "__main__":
    pass
