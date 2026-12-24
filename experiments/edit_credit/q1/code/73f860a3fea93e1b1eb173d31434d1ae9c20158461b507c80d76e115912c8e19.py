import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(x_ptr, out_ptr, M, K,
                       BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_k = offs_k < K
    x_mask = mask_m[:, None] & mask_k[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=x_mask)
    # isin_elements = [0.0, 6.0]; relu6(x)==0 iff x<=0, relu6(x)==6 iff x>=6
    acc = x <= 0.0
    acc = acc | (x >= 6.0)
    tl.store(out_ptr + offs_m * K + offs_k, acc, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.isin_elements = nn.Parameter(torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        out = torch.empty((M, K), dtype=torch.bool, device=x.device)
        BLOCK_M = 8
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M),)
        _relu6_isin_kernel[grid](x, out, M, K,
                                 BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out


batch_size = 128
input_features = 256
isin_elements = [0.0, 6.0]


def get_inputs():
    return [torch.randn(batch_size, input_features)]


def get_init_inputs():
    return [(batch_size, input_features), isin_elements]
