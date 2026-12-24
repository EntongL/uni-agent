import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_leakyrelu_kernel(
    x_ptr, idx_ptr, out_ptr,
    B, F, H, W, K,
    stride_xb, stride_xf, stride_xh, stride_xw,
    stride_ob, stride_of, stride_oh, stride_ow,
    negative_slope,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (K * H * W)
    rem = pid % (K * H * W)
    k = rem // (H * W)
    rem2 = rem % (H * W)
    h = rem2 // W
    w = rem2 % W

    idx = tl.load(idx_ptr + k)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W

    x_base = x_ptr + b * stride_xb + idx * stride_xf + h * stride_xh + w
    x = tl.load(x_base + offs * stride_xw, mask=mask)

    y = tl.where(x > 0, x, negative_slope * x)

    out_base = out_ptr + b * stride_ob + k * stride_of + h * stride_oh + w
    tl.store(out_base + offs * stride_ow, y, mask=mask)


@triton.jit
def _index_select_leakyrelu_loop_kernel(
    x_ptr, idx_ptr, out_ptr,
    B, F, H, W, K,
    stride_xb, stride_xf, stride_xh, stride_xw,
    stride_ob, stride_of, stride_oh, stride_ow,
    negative_slope,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * K * H * W

    offs = tl.arange(0, BLOCK_SIZE)

    for t in tl.range(pid, total, nprog):
        b = t // (K * H * W)
        rem = t % (K * H * W)
        k = rem // (H * W)
        rem2 = rem % (H * W)
        h = rem2 // W
        w = rem2 % W

        idx = tl.load(idx_ptr + k)

        mask = offs < W

        x_base = x_ptr + b * stride_xb + idx * stride_xf + h * stride_xh + w
        x = tl.load(x_base + offs * stride_xw, mask=mask)

        y = tl.where(x > 0, x, negative_slope * x)

        out_base = out_ptr + b * stride_ob + k * stride_of + h * stride_oh + w
        tl.store(out_base + offs * stride_ow, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, dim, indices):
        super().__init__()
        self.negative_slope = negative_slope
        self.dim = dim
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long))

    def forward(self, x):
        B, F, H, W = x.shape
        K = self.indices.shape[0]
        out = torch.empty((B, K, H, W), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(W)
        total = B * K * H * W
        if total <= 65535:
            grid = (total,)
            _index_select_leakyrelu_kernel[grid](
                x, self.indices, out,
                B, F, H, W, K,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                self.negative_slope,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            grid = (256,)
            _index_select_leakyrelu_loop_kernel[grid](
                x, self.indices, out,
                B, F, H, W, K,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                self.negative_slope,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return out
