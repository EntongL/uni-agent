import torch
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_flat(
    X, OUT,
    B, C, H_in, W_in, H_out, W_out,
    MAX_POOL_H: tl.constexpr,
    MAX_POOL_W: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Each program handles BLOCK_SIZE output elements (flattened over H_out*W_out for one b,c)."""
    pid_bc = tl.program_id(0)
    pid_tile = tl.program_id(1)

    pid_b = pid_bc // C
    pid_c = pid_bc % C

    total_out_spatial = H_out * W_out
    tile_start = pid_tile * BLOCK_SIZE
    elem_offs = tile_start + tl.arange(0, BLOCK_SIZE)
    elem_mask = elem_offs < total_out_spatial

    # Convert flat spatial index to (oh, ow)
    oh = elem_offs // W_out
    ow = elem_offs % W_out

    # Compute input bounds for each element
    inh0 = (oh * H_in) // H_out
    inh1 = ((oh + 1) * H_in + H_out - 1) // H_out
    inw0 = (ow * W_in) // W_out
    inw1 = ((ow + 1) * W_in + W_out - 1) // W_out

    x_base = X + (pid_b * C).to(tl.int64) * (H_in * W_in)

    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    cnt = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    for ih in tl.range(0, MAX_POOL_H):
        for iw in tl.range(0, MAX_POOL_W):
            inh_idx = inh0 + ih
            inw_idx = inw0 + iw
            valid = elem_mask & (inh_idx < inh1) & (inw_idx < inw1) & (inh_idx < H_in) & (inw_idx < W_in)
            addr = x_base + inh_idx.to(tl.int64) * W_in + inw_idx
            vals = tl.load(addr, mask=valid, other=0.0)
            acc += vals
            cnt += valid.to(X.dtype.element_ty)

    cnt = tl.where(cnt == 0, 1, cnt)
    result = tl.sigmoid(acc / cnt)

    out_base = OUT + (pid_b * C).to(tl.int64) * (H_out * W_out)
    tl.store(out_base + elem_offs, result, mask=elem_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        if isinstance(self.out_features, int):
            H_out = self.out_features
            W_out = self.out_features
        else:
            H_out, W_out = self.out_features

        out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)

        # Max pool sizes
        max_pool_h = (H_in - 1) // H_out + 1
        max_pool_w = (W_in - 1) // W_out + 1

        total_spatial = H_out * W_out
        BLOCK_SIZE = min(triton.next_power_of_2(total_spatial), 1024)
        num_tiles = triton.cdiv(total_spatial, BLOCK_SIZE)

        grid = (B * C, num_tiles)

        _adaptive_avgpool2d_sigmoid_flat[grid](
            x, out,
            B, C, H_in, W_in, H_out, W_out,
            MAX_POOL_H=max_pool_h,
            MAX_POOL_W=max_pool_w,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
