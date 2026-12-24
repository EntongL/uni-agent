import torch
import triton
import triton.language as tl


@triton.jit
def _pad_clamp_kernel(X, Out, min_val, max_val,
                       pad_l, pad_t, pv,
                       batch_size, height, width, out_height, out_width,
                       NUM_PROGS, TILE: tl.constexpr):
    pid = tl.program_id(0)
    total_elems = batch_size * out_height * out_width
    elems_per_prog = total_elems // NUM_PROGS
    start = pid * elems_per_prog
    end = min(start + elems_per_prog, total_elems)
    for i in range(start, end, TILE):
        idx = i + tl.arange(0, TILE)
        mask = idx < end
        # idx is linear index into [batch, out_h, out_w]
        b = idx // (out_height * out_width)
        rem = idx % (out_height * out_width)
        oh = rem // out_width
        ow = rem % out_width
        ih = oh - pad_t
        iw = ow - pad_l
        valid_in = (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width)
        vals = tl.load(X + b * height * width + ih * width + iw,
                       mask=mask & valid_in, other=0.0)
        vals = tl.minimum(tl.maximum(vals, min_val), max_val)
        vals = tl.where(valid_in & mask, vals, pv)
        tl.store(Out + idx, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        pad_l, pad_r, pad_t, pad_b = self.pad_size
        height, width = x.shape[-2], x.shape[-1]
        out_height = height + pad_t + pad_b
        out_width = width + pad_l + pad_r
        out = torch.empty((x.shape[0], x.shape[1], out_height, out_width),
                          device=x.device, dtype=x.dtype)
        NUM_PROGS = 256
        TILE = 4096
        grid = (NUM_PROGS,)
        for ch in range(x.shape[1]):
            _pad_clamp_kernel[grid](x[:, ch], out[:, ch],
                                    self.min_val, self.max_val,
                                    pad_l, pad_t, self.padding_value,
                                    x.shape[0], height, width,
                                    out_height, out_width,
                                    NUM_PROGS, TILE=TILE, num_warps=8)
        return out
