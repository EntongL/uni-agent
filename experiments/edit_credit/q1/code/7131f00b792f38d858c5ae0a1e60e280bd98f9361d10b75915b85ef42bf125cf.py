import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_fused_kernel(
    x_ptr,
    w1_ptr,
    w2_ptr,
    out_ptr,
    M,      # leading dim size (x.size(0))
    C,      # channel dim size (x.size(1))
    K,      # trailing dim size (x.size(2) * x.size(3))
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * C * K

    # decompose flat index -> (m, c, k)
    c = (offs // K) % C
    # channel weight for each element
    w1 = tl.load(w1_ptr + c, mask=mask, other=0.0)
    w2 = tl.load(w2_ptr + c, mask=mask, other=0.0)

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # first PReLU
    x = tl.where(x > 0, x, x * w1)
    # second PReLU
    x = tl.where(x > 0, x, x * w2)

    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)
        self.num_parameters = num_parameters

    def forward(self, x):
        out = torch.empty_like(x)
        M, C, H, W = x.shape
        K = H * W
        total = M * C * K

        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)

        _prelu_fused_kernel[grid](
            x,
            self.prelu1.weight,
            self.prelu2.weight,
            out,
            M,
            C,
            K,
            BLOCK=BLOCK,
        )
        return out
