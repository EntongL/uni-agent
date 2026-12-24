import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(x_ptr, out_ptr, num_features, num_splits,
                       batch, height, width, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements = batch * (num_features*2) * height * width
    total = batch * (num_features * 2) * height * width
    for off in range(0, total, BLOCK * tl.num_programs(0)):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        val = tl.load(x_ptr + idx, mask=mask, other=0)
        # remainder by num_splits
        res = tl.fmod(val, num_splits)
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, num_splits):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.num_splits = num_splits

    def forward(self, x):
        out = torch.empty_like(x)
        batch, channels, height, width = x.shape
        total = batch * channels * height * width
        BLOCK = 1024
        grid = (256,)
        _remainder_kernel[grid](
            x, out, self.num_features, self.num_splits,
            batch, height, width, BLOCK=BLOCK,
        )
        return out
