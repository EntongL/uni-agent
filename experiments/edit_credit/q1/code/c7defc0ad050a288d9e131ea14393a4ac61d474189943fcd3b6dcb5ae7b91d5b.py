import torch
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(X, Out, H_OUT, W_OUT, H_IN, W_IN, H1, W1, SCALE, BATCH, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_elements = BATCH * H_OUT * W_OUT
    stride = num_progs * BLOCK
    PI_180 = 0.017453292519943295
    for base in range(pid * BLOCK, total_elements, stride):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total_elements
        ow = idx % W_OUT
        rem = idx // W_OUT
        oh = rem % H_OUT
        b = rem // H_OUT
        ih = oh - H1
        iw = ow - W1
        valid = mask & (ih >= 0) & (ih < H_IN) & (iw >= 0) & (iw < W_IN)
        x_val = tl.load(X + ((b * H_IN + ih) * W_IN) + iw, mask=valid, other=0.0)
        result = x_val * PI_180 * SCALE
        tl.store(Out + idx, result, mask=mask)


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
        BLOCK = 8192
        grid = (256,)
        _pad_deg2rad_kernel[grid](
            x, out, h_out, w_out, height, width,
            self.pad_height_1, self.pad_width_1,
            self.radian_scaling, batch,
            BLOCK=BLOCK,
        )
        return out
