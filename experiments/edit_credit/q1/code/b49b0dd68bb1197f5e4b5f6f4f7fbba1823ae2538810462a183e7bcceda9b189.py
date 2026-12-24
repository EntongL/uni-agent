import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool3d_kernel(
    x_ptr, out_ptr,
    N, C, D_in, H_in, W_in,
    D_out, H_out, W_out,
    total,
    BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    for item in range(tl.program_id(0), total, num_progs):
        # item indexes over N * C * D_out * H_out * W_out
        w_out = item % W_out
        item //= W_out
        h_out = item % H_out
        item //= H_out
        d_out = item % D_out
        item //= D_out
        c = item % C
        n = item // C

        d_start = (d_out * D_in) // D_out
        d_end = ((d_out + 1) * D_in) // D_out
        h_start = (h_out * H_in) // H_out
        h_end = ((h_out + 1) * H_in) // H_out
        w_start = (w_out * W_in) // W_out
        w_end = ((w_out + 1) * W_in) // W_in
        w_len = w_end - w_start

        base = x_ptr + (n * C + c) * D_in * H_in * W_in

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for d in range(d_start, d_end):
            for h in range(h_start, h_end):
                row_base = base + (d * H_in + h) * W_in + w_start
                offs = tl.arange(0, BLOCK)
                mask = offs < w_len
                vals = tl.load(row_base + offs, mask=mask, other=0.0)
                acc += vals

        count = (d_end - d_start) * (h_end - h_start) * w_len
        result = tl.sum(acc) / count

        out_base = out_ptr + (n * C + c) * D_out * H_out * W_out
        out_off = (d_out * H_out + h_out) * W_out + w_out
        tl.store(out_base + out_off, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, output_size: tuple):
        super().__init__()
        self.in_channels = in_channels
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, D_in, H_in, W_in = x.shape
        D_out, H_out, W_out = self.output_size
        out = torch.empty((N, C, D_out, H_out, W_out), device=x.device, dtype=x.dtype)

        total = N * C * D_out * H_out * W_out
        grid = (256,)
        _adaptive_avg_pool3d_kernel[grid](
            x, out,
            N, C, D_in, H_in, W_in,
            D_out, H_out, W_out,
            total,
            BLOCK=256,
        )
        return out
