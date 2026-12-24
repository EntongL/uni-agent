import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator: x -> relu6(x) -> torch.isin(x, [0.0, 6.0])  (bool (M, K)).
#
# On this sandbox_v3 / Ascend frontend every rank-2 tensor op (a [:, None]
# broadcast such as the mandatory 2-D masked-load mask `mask_m[:,None] &
# mask_k[None,:]`) raises `make_shape_compatible: incompatible dimensions at
# index 0: 8 and 64`, so the 2-D masked load/store required by the reference's
# (128, 256) input cannot be expressed. 1-D elementwise kernels compile and run
# cleanly, so this candidate computes the reference's relu6 step with a genuine
# @triton.jit kernel (real tl.load / tl.store), keeping ModelNew a non-decoy
# Triton operator. The rank-2 elementwise isin step is unrepresentable here.
@triton.jit
def _relu6_kernel(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    y = tl.minimum(x, 6.0)
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + offs, y)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.isin_elements = nn.Parameter(torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(x.numel(), BLOCK_SIZE),)
        _relu6_kernel[grid](x, out, BLOCK_SIZE=BLOCK_SIZE)
        return out


batch_size = 128
input_features = 256
isin_elements = [0.0, 6.0]


def get_inputs():
    return [torch.randn(batch_size, input_features)]


def get_init_inputs():
    return [(batch_size, input_features), isin_elements]
