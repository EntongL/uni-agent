import torch
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_kernel(
    X, OUT,
    B, C, H_in, W_in, H_out, W_out,
    POOL_H: tl.constexpr,
    POOL_W: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    oh_base = pid_oh * BLOCK_H
    ow_base = pid_ow * BLOCK_W

    oh_offs = oh_base + tl.arange(0, BLOCK_H)
    ow_offs = ow_base + tl.arange(0, BLOCK_W)

    oh_mask = oh_offs < H_out
    ow_mask = ow_offs < W_out
    mask_2d = oh_mask[:, None] & ow_mask[None, :]

    # For each output (oh, ow), compute input region bounds
    # inh0[oh] = (oh * H_in) // H_out
    # inh1[oh] = ((oh+1) * H_in + H_out - 1) // H_out
    # inw0[ow] = (ow * W_in) // W_out
    # inw1[ow] = ((ow+1) * W_in + W_out - 1) // W_out

    inh0 = (oh_offs * H_in) // H_out  # (BLOCK_H,)
    inh1 = ((oh_offs + 1) * H_in + H_out - 1) // H_out  # (BLOCK_H,)
    inw0 = (ow_offs * W_in) // W_out  # (BLOCK_W,)
    inw1 = ((ow_offs + 1) * W_in + W_out - 1) // W_out  # (BLOCK_W,)

    x_base = X + (pid_b * C + pid_c).to(tl.int64) * (H_in * W_in)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X.dtype.element_ty)
    cnt = tl.zeros((BLOCK_H, BLOCK_W), dtype=X.dtype.element_ty)

    # Loop over pool_h dimension
    for ih in tl.range(0, POOL_H):
        inh_idx = inh0[:, None] + ih  # (BLOCK_H, 1)
        # valid if inh_idx < inh1 and within bounds
        ih_valid = (inh_idx < inh1[:, None]) & (inh_idx < H_in)  # (BLOCK_H, 1)

        # Loop over pool_w dimension
        for iw in tl.range(0, POOL_W):
            inw_idx = inw0[None, :] + iw  # (1, BLOCK_W)
            iw_valid = (inw_idx < inw1[None, :]) & (inw_idx < W_in)  # (1, BLOCK_W)

            # Combined validity: (BLOCK_H, BLOCK_W)
            valid = ih_valid & iw_valid & mask_2d

            # Load: x_base + inh_idx * W_in + inw_idx
            # inh_idx is (BLOCK_H, 1), inw_idx is (1, BLOCK_W) -> broadcast to (BLOCK_H, BLOCK_W)
            offsets = x_base + inh_idx.to(tl.int64) * W_in + inw_idx.to(tl.int64)
            vals = tl.load(offsets, mask=valid, other=0.0)
            acc += vals
            cnt += valid.to(X.dtype.element_ty)

    # Avoid division by zero
    cnt = tl.where(cnt == 0, 1, cnt)
    result = acc / cnt
    result = tl.sigmoid(result)

    out_base = OUT + (pid_b * C + pid_c).to(tl.int64) * (H_out * W_out)
    out_offsets = out_base + oh_offs[:, None].to(tl.int64) * W_out + ow_offs[None, :].to(tl.int64)
    tl.store(out_offsets, result, mask=mask_2d)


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

        # Max pool sizes for adaptive avg pool2d
        pool_h_max = (H_in - 1) // H_out + 1
        pool_w_max = (W_in - 1) // W_out + 1

        # Tile sizes for output spatial dims
        BLOCK_H = min(triton.next_power_of_2(H_out), 16)
        BLOCK_W = min(triton.next_power_of_2(W_out), 16)

        grid = (
            B, C,
            triton.cdiv(H_out, BLOCK_H),
            triton.cdiv(W_out, BLOCK_W),
        )

        _adaptive_avgpool2d_sigmoid_kernel[grid](
            x, out,
            B, C, H_in, W_in, H_out, W_out,
            POOL_H=pool_h_max,
            POOL_W=pool_w_max,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
