import torch
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(X, Out, H_OUT, W_OUT, H_IN, W_IN, H1, W1, SCALE, BATCH, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_rows = BATCH * H_OUT
    rows_per_prog = (total_rows + num_progs - 1) // num_progs
    row_start = pid * rows_per_prog
    row_end = min(row_start + rows_per_prog, total_rows)
    PI_180 = 0.017453292519943295
    for r0 in range(row_start, row_end, BLOCK_H):
        rows = r0 + tl.arange(0, BLOCK_H)
        row_mask = rows < row_end
        b = rows // H_OUT
        oh = rows % H_OUT
        ih = oh - H1
        # process width in one shot (W_OUT <= 259, use 256+32)
        w_idx = tl.arange(0, 288)
        w_mask = w_idx < W_OUT
        iw = w_idx - W1
        valid = row_mask[:, None] & w_mask[None, :] & (ih >= 0)[:, None] & (ih < H_IN)[:, None] & (iw >= 0)[None, :] & (iw < W_IN)[None, :]
        x_val = tl.load(X + (b * H_IN + ih)[:, None] * W_IN + iw[None, :], mask=valid, other=0.0)
        result = x_val * PI_180 * SCALE
        tl.store(Out + (b * H_OUT + oh)[:, None] * W_OUT + w_idx[None, :], result, mask=row_mask[:, None] & w_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        batch, ch, height, width = x.shape
        h_out = height + self.pad_height_1 + self.pad_height_2
        w_out = width + self.pad_width_1 + self.pad_width_2
        out = torch.empty((batch, ch, h_out, w_out), dtype=x.dtype, device=x.device)
        grid = (256,)
        _pad_deg2rad_kernel[grid](
            x, out, h_out, w_out, height, width,
            self.pad_height_1, self.pad_width_1,
            self.radian_scaling, batch,
            BLOCK_H=16,
        )
        return out
