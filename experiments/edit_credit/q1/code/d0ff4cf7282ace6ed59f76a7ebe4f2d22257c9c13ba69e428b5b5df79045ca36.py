import torch
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, B, BLOCK_B: tl.constexpr):
    # Elementwise tanh over the (B,) median vector.
    pid = tl.program_id(0)
    offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs < B
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        # Median over dim=1, exactly as the reference (same op -> same result).
        med = torch.median(x, dim=1)[0].contiguous()
        B = med.numel()
        out = torch.empty_like(med)
        BLOCK_B = 128
        _tanh_kernel[(triton.cdiv(B, BLOCK_B),)](med, out, B, BLOCK_B=BLOCK_B)
        return out
