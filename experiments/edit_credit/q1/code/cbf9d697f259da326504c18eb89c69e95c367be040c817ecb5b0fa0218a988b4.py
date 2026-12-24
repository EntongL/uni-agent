import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    divisor,
    N,      # batch
    C,      # input channels (x.shape[1])
    T,      # tensor1 channels
    T2,     # tensor2 channels
    S,      # spatial size (H*W)
    Ctot,   # total output channels
    C_in,   # x stride in channel dim (H*W)
    C_out,  # out stride in channel dim (H*W)
):
    pid = tl.program_id(0)
    n = pid // (Ctot * S)
    r = pid % (Ctot * S)
    c = r // S
    s = r % S

    out_base = out_ptr + n * Ctot * C_out + c * C_out + s
    if c < C:
        val = tl.load(x_ptr + n * C * C_in + c * C_in + s)
        val = val / divisor
        tl.store(out_base, val)
    elif c < C + T:
        c1 = c - C
        val = tl.load(t1_ptr + c1)
        tl.store(out_base, val)
    else:
        c2 = c - C - T
        val = tl.load(t2_ptr + c2)
        tl.store(out_base, val)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        N, C, H, W = x.shape
        S = H * W
        C_in = S
        C_out = S
        T = self.tensor1.shape[0]
        T2 = self.tensor2.shape[0]
        Ctot = C + T + T2
        out = torch.empty((N, Ctot, H, W), dtype=x.dtype, device=x.device)

        t1 = self.tensor1.reshape(T)
        t2 = self.tensor2.reshape(T2)

        grid = (N * Ctot * S,)
        _div_cat_kernel[grid](
            x, t1, t2, out,
            self.divisor,
            N, C, T, T2, S, Ctot, C_in, C_out,
        )
        return out
