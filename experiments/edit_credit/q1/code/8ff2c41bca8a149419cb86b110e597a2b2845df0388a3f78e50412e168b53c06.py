import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool3d_kernel(
    x_ptr, out_ptr,
    N, C, D_in, H_in, W_in,
    D_out, H_out, W_out,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c, d_out, h_out) and loops over w_out.
    pid = tl.program_id(0)
    # total programs = N * C * D_out * H_out
    h_out = pid % H_out
    pid //= H_out
    d_out = pid % D_out
    pid //= D_out
    c = pid % C
    n = pid // C

    # input spatial ranges for this output cell
    d_start = (d_out * D_in) // D_out
    d_end = ((d_out + 1) * D_in) // D_out
    h_start = (h_out * H_in) // H_out
    h_end = ((h_out + 1) * H_in) // H_out

    # base pointer for this (n, c)
    base = x_ptr + (n * C + c) * D_in * H_in * W_in

    for w_out in range(W_out):
        w_start = (w_out * W_in) // W_out
        w_end = ((w_out + 1) * W_in) // W_in

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        count = 0
        for d in range(d_start, d_end):
            for h in range(h_start, h_end):
                row_base = base + (d * H_in + h) * W_in + w_start
                offs = tl.arange(0, BLOCK)
                mask = offs < (w_end - w_start)
                vals = tl.load(row_base + offs, mask=mask, other=0.0)
                acc += vals
                count += tl.sum(mask.to(tl.float32))

        result = acc / count
        out_base = out_ptr + (n * C + c) * D_out * H_out * W_out
        out_off = (d_out * H_out + h_out) * W_out + w_out
        tl.store(out_base + out_off, tl.sum(result))


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, output_size: tuple):
        super().__init__()
        self.in_channels = in_channels
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, D_in, H_in, W_in = x.shape
        D_out, H_out, W_out = self.output_size
        out = torch.empty((N, C, D_out, H_out, W_out), device=x.device, dtype=x.dtype)

        grid = (N * C * D_out * H_out,)
        _adaptive_avg_pool3d_kernel[grid](
            x, out,
            N, C, D_in, H_in, W_in,
            D_out, H_out, W_out,
            BLOCK=256,
        )
        return out
