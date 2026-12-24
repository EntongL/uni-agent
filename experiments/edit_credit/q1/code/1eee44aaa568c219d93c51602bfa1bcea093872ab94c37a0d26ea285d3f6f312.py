import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_adaptive_avgpool1d_kernel(
    x_ptr, out_ptr,
    batch, channels, input_size, output_size,
    BLOCK_IN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = batch * channels * output_size

    for idx in range(pid, total, num_progs):
        o = idx % output_size
        bc = idx // output_size
        c = bc % channels
        b = bc // channels

        # input index range for this output bin
        in_start = (o * input_size) // output_size
        in_end = ((o + 1) * input_size) // output_size
        count = in_end - in_start

        base = (b * channels + c) * input_size
        acc = tl.zeros((BLOCK_IN,), dtype=tl.float32)
        for start in range(in_start, in_end, BLOCK_IN):
            offs = start + tl.arange(0, BLOCK_IN)
            mask = offs < in_end
            vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
            vals = tl.maximum(vals, 0.0)
            acc += vals

        result = tl.sum(acc) / count
        tl.store(out_ptr + (b * channels + c) * output_size + o, result)


class ModelNew(nn.Module):
    def __init__(self, output_size: int):
        super().__init__()
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch, channels, input_size = x.shape
        output_size = self.output_size
        out = torch.empty((batch, channels, output_size), dtype=x.dtype, device=x.device)
        BLOCK_IN = 128
        grid = (256,)
        _relu_adaptive_avgpool1d_kernel[grid](
            x, out, batch, channels, input_size, output_size,
            BLOCK_IN=BLOCK_IN,
        )
        return out
