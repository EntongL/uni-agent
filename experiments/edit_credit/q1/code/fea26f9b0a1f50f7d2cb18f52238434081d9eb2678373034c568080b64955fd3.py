import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr):
    # x shape: [64, 128, 512, 1024], reduce along dim=1 (size 128)
    # output shape: [64, 1, 512, 1024]
    # Use grid of 65536 programs (max allowed is 65535, use 65536? No, use 32768)
    # Actually let's use a grid that maps directly to (i0, i2) pairs
    # There are 64 * 512 = 32768 such pairs
    # For each pair, we need to compute max over 128 values for each of 1024 i3 values
    # So each program handles one (i0, i2) pair and loops over i3

    pid = tl.program_id(0)
    # pid maps to (i0, i2): i0 = pid // 512, i2 = pid % 512
    i0 = pid // 512
    i2 = pid % 512

    i1_offsets = tl.arange(0, 128)
    # Process i3 in chunks of 128
    i3_chunk = tl.arange(0, 128)

    for i3_base in range(0, 1024, 128):
        # Load [128, 128] block: x[i0, i1, i2, i3_base + i3_chunk]
        base = i0 * 128 * 512 * 1024 + i2 * 1024 + i3_base
        vals = tl.load(x_ptr + base + i1_offsets[:, None] * 512 * 1024 + i3_chunk[None, :])
        result = tl.log2(tl.max(vals, axis=0))
        out_base = i0 * 512 * 1024 + i2 * 1024 + i3_base
        tl.store(out_ptr + out_base + i3_chunk, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        # Grid: 64 * 512 = 32768 programs
        grid = (32768,)
        _max_log2_kernel[grid](x, out)
        return out
