import torch
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(X, Out, H_OUT, W_OUT, H_IN, W_IN, H1, W1, SCALE, BATCH, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_rows = BATCH * H_OUT
    rows_per_prog = (total_rows + num_progs - 1) // num_progs
    row_start = pid * rows_per_prog
    row_end = min(row_start + rows_per_prog, total_rows)
    PI_180 = 0.017453292519943295
    for row in range(row_start, row_end):
        b = row // H_OUT
        oh = row % H_OUT
        ih = oh - H1
        for w0 in range(0, W_OUT, BLOCK_W):
            w_idx = w0 + tl.arange(0, BLOCK_W)
            w_mask = w_idx < W_OUT
            iw = w_idx - W1
            valid = w_mask & (ih >= 0) & (ih < H_IN) & (iw >= 0) & (iw < W_IN)
            x_val = tl.load(X + (b * H_IN + ih) * W_IN + iw, mask=valid, other=0.0)
            result = x_val * PI_180 * SCALE
            tl.store(Out + (b * H_OUT + oh) * W_OUT + w_idx, result, mask=w_mask)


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
            BLOCK_H=32, BLOCK_W=256,
        )
        return out
