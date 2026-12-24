import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool2d_relu_kernel(
    X, OUT,
    C, in_H, in_W, out_H, out_W,
    in_HW: tl.constexpr,
):
    # Each program handles one (n, c, oh, ow) output element
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    # Compute input row/col ranges for this output element
    h_start = (pid_oh * in_H) // out_H
    h_end = ((pid_oh + 1) * in_H) // out_H
    w_start = (pid_ow * in_W) // out_W
    w_end = ((pid_ow + 1) * in_W) // out_W

    h_cnt = h_end - h_start
    w_cnt = w_end - w_start

    # Base pointer for this (n, c) slice: X is (N, C, in_H, in_W) contiguous
    base = X + (pid_n * C + pid_c) * in_HW

    # Accumulate sum over the pooling region using a 1-element vector
    _acc = tl.zeros((1,), dtype=X.dtype.element_ty)

    for hi in tl.range(h_start, h_end):
        row_base = base + hi * in_W
        for wi in tl.range(w_start, w_end):
            val = tl.load(row_base + wi)
            _acc += val.reshape(1)

    avg = tl.sum(_acc) / (h_cnt * w_cnt).to(X.dtype.element_ty)
    # ReLU
    avg = tl.maximum(avg, tl.zeros((), dtype=X.dtype.element_ty))

    # Store to output: OUT layout (N, C, out_H, out_W)
    out_ptr = OUT + ((pid_n * C + pid_c) * out_H + pid_oh) * out_W + pid_ow
    tl.store(out_ptr, avg)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, in_H, in_W = x.shape
        out_H, out_W = self.output_size
        in_HW = in_H * in_W

        out = torch.empty((N, C, out_H, out_W), device=x.device, dtype=x.dtype)

        grid = (N, C, out_H, out_W)
        _adaptive_avg_pool2d_relu_kernel[grid](
            x, out,
            C, in_H, in_W, out_H, out_W,
            in_HW=in_HW,
        )
        return out
