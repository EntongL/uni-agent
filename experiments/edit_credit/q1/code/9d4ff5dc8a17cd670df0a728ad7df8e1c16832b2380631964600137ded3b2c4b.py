import torch
import triton
import triton.language as tl


@triton.jit
def _mul_roll_kernel(x, out, n_features, height, width,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # combined (batch, feature, height) index
    # We process one output position (b, f, h) across width in blocks.
    # out[b, f, h, w] = x[b, (f-1) % n_features, h, w] * n_features
    b = row // (n_features * height)
    rem = row % (n_features * height)
    f = rem // height
    h = rem % height
    src_f = (f - 1) % n_features

    base_src = (b * n_features + src_f) * height * width + h * width
    base_out = (b * n_features + f) * height * width + h * width

    for block_start in tl.range(0, width, BLOCK_SIZE):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < width
        vals = tl.load(x + base_src + offsets, mask=mask)
        tl.store(out + base_out + offsets, vals * n_features, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.n_features = n_features

    def forward(self, x):
        batch_size, n_features, height, width = x.shape
        out = torch.empty_like(x)
        rows = batch_size * n_features * height
        BLOCK_SIZE = 128
        grid = (rows,)
        _mul_roll_kernel[grid](x, out, n_features, height, width,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
