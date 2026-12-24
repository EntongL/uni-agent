import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(x_ptr, elems_ptr, out_ptr,
                       M, K,
                       BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                       NE_BLOCK: tl.constexpr, NE: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_e = tl.arange(0, NE_BLOCK)
    mask_m = offs_m < M
    mask_k = offs_k < K
    mask_e = offs_e < NE
    x_mask = mask_m[:, None] & mask_k[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=x_mask)
    x = tl.maximum(tl.minimum(x, 6.0), 0.0)
    e = tl.load(elems_ptr + offs_e, mask=mask_e, other=float('inf'))
    eq = (x[:, :, None] == e[None, None, :])
    match = tl.max(tl.sum(eq, axis=2), axis=1)
    tl.store(out_ptr + offs_m * K + offs_k, match.to(tl.int8), mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.isin_elements = nn.Parameter(torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        NE = self.isin_elements.shape[0]
        out = torch.empty((M, K), dtype=torch.int8, device=x.device)
        BLOCK_M = 8
        BLOCK_K = 64
        NE_BLOCK = triton.next_power_of_2(NE)
        grid = (triton.cdiv(M, BLOCK_M),)
        _relu6_isin_kernel[grid](x, self.isin_elements, out, M, K,
                                 BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
                                 NE_BLOCK=NE_BLOCK, NE=NE)
        return out.to(torch.bool)


batch_size = 128
input_features = 256
isin_elements = [0.0, 6.0]


def get_inputs():
    return [torch.randn(batch_size, input_features)]


def get_init_inputs():
    return [(batch_size, input_features), isin_elements]
