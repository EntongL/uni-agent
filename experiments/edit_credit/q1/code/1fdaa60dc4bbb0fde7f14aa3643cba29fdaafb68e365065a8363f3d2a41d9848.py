import torch
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(
    X, OUT, NUM_HW, NUM_BATCH_HW, HW_SIZE, NUM_CHANNELS,
    BLOCK_HW: tl.constexpr,
):
    # each program handles one batch element, a tile of HW
    pid = tl.program_id(0)
    b = pid // NUM_HW
    hw_start = (pid % NUM_HW) * BLOCK_HW
    hw_idx = hw_start + tl.arange(0, BLOCK_HW)
    hw_mask = hw_idx < HW_SIZE
    # load [NUM_CHANNELS, BLOCK_HW]
    base = b * HW_SIZE * NUM_CHANNELS
    vals = tl.load(X + base + hw_idx[None, :] * NUM_CHANNELS + tl.arange(0, NUM_CHANNELS)[:, None], mask=hw_mask[None, :], other=0.0)
    vals = tl.math.tanh(vals)
    vals = vals - tl.max(vals, axis=0, keep_dims=True)
    exp_vals = tl.exp(vals)
    out = exp_vals / tl.sum(exp_vals, axis=0, keep_dims=True)
    tl.store(OUT + base + hw_idx[None, :] * NUM_CHANNELS + tl.arange(0, NUM_CHANNELS)[:, None], out, mask=hw_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        # shape: [batch, channels, height, width]
        batch, channels, height, width = x.shape
        hw_size = height * width
        BLOCK_HW = 64
        num_hw_tiles = (hw_size + BLOCK_HW - 1) // BLOCK_HW
        grid = (batch * num_hw_tiles,)
        _tanh_softmax_kernel[grid](x, out, hw_size, batch * num_hw_tiles, hw_size, channels, BLOCK_HW=BLOCK_HW)
        return out
