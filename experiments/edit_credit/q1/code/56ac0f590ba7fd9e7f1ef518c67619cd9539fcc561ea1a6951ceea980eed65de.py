import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(x_ptr, out_ptr, N, C, H, W, H_out, W_out):
    # Each program handles one (n, c) plane
    plane = tl.program_id(0)
    n = plane // C
    c = plane % C

    # Input plane base offset
    # x layout: [N, C, H, W] contiguous
    in_base = (n * C + c) * H * W
    out_base = (n * C + c) * H_out * W_out

    for oh in range(H_out):
        for ow in range(W_out):
            # load 2x2 block
            h0 = oh * 2
            w0 = ow * 2
            a = tl.load(x_ptr + in_base + (h0) * W + (w0))
            b = tl.load(x_ptr + in_base + (h0) * W + (w0 + 1))
            cc = tl.load(x_ptr + in_base + (h0 + 1) * W + (w0))
            d = tl.load(x_ptr + in_base + (h0 + 1) * W + (w0 + 1))
            m = tl.maximum(tl.maximum(a, b), tl.maximum(cc, d))
            tl.store(out_ptr + out_base + oh * W_out + ow, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        H_out = H // 2
        W_out = W // 2
        out = torch.empty((N, C, H_out, W_out), device=x.device, dtype=x.dtype)
        grid = (N * C,)
        _maxpool2d_kernel[grid](x, out, N, C, H, W, H_out, W_out)
        return out
