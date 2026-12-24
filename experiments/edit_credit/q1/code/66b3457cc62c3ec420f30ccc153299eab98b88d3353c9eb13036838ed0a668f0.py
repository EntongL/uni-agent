import torch
import triton
import triton.language as tl


@triton.jit
def _clip_deg2rad_kernel(x_ptr, out_ptr, n_elements, clip_min, clip_max, degrees, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = n_elements
    # each program handles a contiguous chunk, looping in BLOCK tiles
    chunk = (total + num_progs - 1) // num_progs
    start = pid * chunk
    end = tl.minimum(start + chunk, total)
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        vals = tl.load(x_ptr + offs, mask=mask)
        vals = tl.minimum(tl.maximum(vals, clip_min), clip_max)
        result = vals * degrees * (3.141592653589793 / 180.0)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, clip_max, degrees):
        super(ModelNew, self).__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.degrees = degrees

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        _clip_deg2rad_kernel[grid](x, out, n_elements, self.clip_min, self.clip_max, self.degrees, BLOCK=4096)
        return out
