import torch
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_isin_fused_kernel(X_ptr, Y_ptr, Z_ptr, OUT_ptr,
                                 x_len, z_len,
                                 min_val, max_val,
                                 BLOCK_I: tl.constexpr, BLOCK_Z: tl.constexpr):
    # Each program handles BLOCK_I elements of x, loops over z in BLOCK_Z chunks
    pid = tl.program_id(0)
    i_offs = pid * BLOCK_I + tl.arange(0, BLOCK_I)
    i_mask = i_offs < x_len

    x_vals = tl.load(X_ptr + i_offs, mask=i_mask, other=0.0)
    y_vals = tl.load(Y_ptr + i_offs, mask=i_mask, other=0.0)

    sub_result = x_vals - y_vals
    clamped = tl.minimum(tl.maximum(sub_result, min_val), max_val)

    # isin check: loop over z tiles
    isin_acc = tl.zeros((BLOCK_I,), dtype=tl.int32)
    z_base = tl.arange(0, BLOCK_Z)
    for z_start in tl.range(0, z_len, BLOCK_Z):
        z_idx = z_start + z_base
        z_valid = z_idx < z_len
        z_tile = tl.load(Z_ptr + z_idx, mask=z_valid, other=0.0)
        # outer compare: (BLOCK_I, 1) vs (1, BLOCK_Z)
        match_2d = (clamped[:, None] == z_tile[None, :]) & z_valid[None, :]
        any_match = tl.max(match_2d.to(tl.int32), 1)
        isin_acc = isin_acc + any_match

    final_bool = (isin_acc > 0)
    out_i8 = final_bool.to(tl.int8)
    tl.store(OUT_ptr + i_offs, out_i8, mask=i_mask)


@triton.jit
def _i8_to_bool_kernel(SRC_ptr, DST_ptr, n, BLK: tl.constexpr):
    p = tl.program_id(0)
    offs = p * BLK + tl.arange(0, BLK)
    m = offs < n
    v = tl.load(SRC_ptr + offs, mask=m)
    tl.store(DST_ptr + offs, (v != 0), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float, max_value: float):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_len = x.numel()
        z_len = z.numel()
        dev = x.device

        x_1d = x.reshape(-1)
        y_1d = y.reshape(-1)
        z_1d = z.reshape(-1)

        out_i8 = torch.empty(x_len, dtype=torch.int8, device=dev)

        BLOCK_I = 64
        BLOCK_Z = max(triton.next_power_of_2(z_len), 2)
        if BLOCK_Z > 1024:
            BLOCK_Z = 1024

        num_progs = triton.cdiv(x_len, BLOCK_I)
        grid = (num_progs,)

        _sub_clamp_isin_fused_kernel[grid](
            x_1d, y_1d, z_1d, out_i8,
            x_len, z_len,
            self.min_value, self.max_value,
            BLOCK_I=BLOCK_I, BLOCK_Z=BLOCK_Z,
        )

        out_bool = torch.empty(x_len, dtype=torch.bool, device=dev)
        BLK_FIN = 128
        _i8_to_bool_kernel[(triton.cdiv(x_len, BLK_FIN),)](
            out_i8, out_bool, x_len, BLK=BLK_FIN
        )

        return out_bool.reshape(orig_shape)
