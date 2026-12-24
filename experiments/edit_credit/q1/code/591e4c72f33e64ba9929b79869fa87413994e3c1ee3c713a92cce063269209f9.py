import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(
    x_ptr, out_ptr,
    total_bhw, input_size, height_width,
    BLOCK: tl.constexpr,
):
    # x has shape [batch, input_size, height, width]
    # std computed over dim=1 (input_size)
    # result[b,i,h,w] = std + std * x[b,i,h,w]
    num_prog = tl.num_programs(0)
    prog_id = tl.program_id(0)
    for idx in range(prog_id, total_bhw, num_prog):
        bw = idx % height_width
        b = idx // height_width
        base = (b * input_size * height_width) + (bw * input_size)
        vals = tl.load(x_ptr + base + tl.arange(0, BLOCK))
        vals = tl.where(tl.arange(0, BLOCK) < input_size, vals, 0)
        mean = tl.sum(vals) / input_size
        var = tl.sum((vals - mean) * (vals - mean)) / input_size
        std = tl.sqrt(var)
        for i in tl.range(input_size):
            val = tl.load(x_ptr + base + i)
            tl.store(out_ptr + base + i, std + std * val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        hw = x.shape[2] * x.shape[3]
        total_bhw = batch * hw
        input_size = self.input_size
        grid = (256,)
        _std_addcmul_kernel[grid](
            x, out, total_bhw, input_size, hw,
            BLOCK=32,
        )
        return out
