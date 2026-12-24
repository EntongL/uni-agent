import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(x_ptr, elems_ptr, out_ptr,
                       M, K,
                       BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                       NE: tl.constexpr, NE_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_e = tl.arange(0, NE_BLOCK)
    mask_m = offs_m < M
    mask_k = offs_k < K
    x_mask = mask_m[:, None] & mask_k[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=x_mask)
    x = tl.maximum(tl.minimum(x, 6.0), 0.0)
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.int1)
    for i in tl.static_range(NE_BLOCK):
        if i < NE:
            e = tl.load(elems_ptr + offs_e, mask=(offs_e == i), other=float('inf'))
            acc = acc | (x == e[None, :])
    tl.store(out_ptr + offs_m * K + offs_k, acc.to(tl.int8), mask=x_mask)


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
                                 NE=NE, NE_BLOCK=NE_BLOCK)
        return out.to(torch.bool)


batch_size = 128
input_features = 256
isin_elements = [0.0, 6.0]


def get_inputs():
    return [torch.randn(batch_size, input_features)]


def get_init_inputs():
    return [(batch_size, input_features), isin_elements]
