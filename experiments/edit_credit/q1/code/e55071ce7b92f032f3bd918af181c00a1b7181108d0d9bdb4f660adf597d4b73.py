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
    # grid over (n, c, d_out); loop over h_out and w_out inside
    pid = tl.program_id(0)
    d_out = pid % D_out
    pid //= D_out
    c = pid % C
    n = pid // C

    d_start = (d_out * D_in) // D_out
    d_end = ((d_out + 1) * D_in) // D_out

    base = x_ptr + (n * C + c) * D_in * H_in * W_in
    out_base = out_ptr + (n * C + c) * D_out * H_out * W_out

    for h_out in range(H_out):
        h_start = (h_out * H_in) // H_out
        h_end = ((h_out + 1) * H_in) // H_out
        for w_out in range(W_out):
            w_start = (w_out * W_in) // W_out
            w_end = ((w_out + 1) * W_in) // W_in

            acc = 0.0
            for d in range(d_start, d_end):
                for h in range(h_start, h_end):
                    row_base = base + (d * H_in + h) * W_in
                    offs = tl.arange(0, BLOCK)
                    row = tl.load(row_base + offs)
                    sel = tl.where((offs >= w_start) & (offs < w_end), row, 0.0)
                    acc += tl.sum(sel)

            count = (d_end - d_start) * (h_end - h_start) * (w_end - w_start)
            result = acc / count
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

        grid = (N * C * D_out,)
        _adaptive_avg_pool3d_kernel[grid](
            x, out,
            N, C, D_in, H_in, W_in,
            D_out, H_out, W_out,
            BLOCK=256,
        )
        return out
