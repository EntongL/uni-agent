import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_broadcast_kernel(x_ptr, bias_ptr, out_ptr,
                               B, F, H, W,
                               NUM_W,
                               BLOCK_SIZE: tl.constexpr):
    # Fixed grid of NUM_PROGS programs (host-side); each loops a strided slice
    # of the flat [B, F, H, W] output with tl.num_programs(0).
    # Value at flat index g: b=g//(F*H*W), f=(g//(H*W))%F, hw=g%(H*W);
    # out = sum_k tanh(x[b,k,hw]) + bias   (broadcast keepdim sum across dim=1).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = B * F * H * W
    bias = tl.load(bias_ptr).to(tl.float32)

    for g in range(pid, total, npg):
        hw = g % (H * W)
        b = g // (F * H * W)
        x_base = x_ptr + b * (F * H * W)
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for k in range(F):
            offs = hw * W + tl.arange(0, BLOCK_SIZE)
            x = tl.load(x_base + k * (H * W) + offs).to(tl.float32)
            acc += tl.math.tanh(x)
        out = acc + bias
        offs = hw * W + tl.arange(0, BLOCK_SIZE)
        tl.store(out_ptr + g * W + offs, out.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias_shape = tuple(bias_shape)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        out = torch.empty((B, F, H, W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(W)
        NUM_PROGS = 256
        _tanh_sum_broadcast_kernel[(NUM_PROGS,)](
            x, self.bias, out, B, F, H, W, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
