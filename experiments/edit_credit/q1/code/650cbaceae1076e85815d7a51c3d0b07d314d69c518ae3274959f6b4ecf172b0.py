import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _seq_add_kernel(
    embedded_ptr,   # [B, D]  (contiguous; in-place)
    param_ptr,      # [P, D]  (stacked param_dict vectors, same order)
    B,              # batch size (num rows)
    D,              # embedding_dim
    P,              # number of params
    BLOCK_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_d = tl.arange(0, BLOCK_D)

    b_mask = offs_b < B
    offs = offs_b[:, None] * D + offs_d[None, :]

    # load the tile, then accumulate each param vector in reference order
    # (mirrors the reference: embedded += param1; embedded += param2; ...)
    acc = tl.load(embedded_ptr + offs, mask=b_mask[:, None], other=0.0)
    for p in tl.range(0, P):
        pv = tl.load(param_ptr + p * D + offs_d)
        acc += pv[None, :]

    tl.store(embedded_ptr + offs, acc, mask=b_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.param_dict = nn.ParameterDict(param_dict)
        self._D = embedding_dim
        self._P = len(param_dict)

    def forward(self, x):
        # reference op 1: embedding lookup -> [B, D]
        embedded = self.embedding(x)
        if not embedded.is_contiguous():
            embedded = embedded.contiguous()

        # reference op 2: sequential param accumulation, kept in Triton
        D = self._D
        P = self._P
        B = embedded.shape[0]
        params = torch.stack([self.param_dict[n] for n in self.param_dict.keys()])  # [P, D]

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_B = 16
        grid = (triton.cdiv(B, BLOCK_B),)
        _seq_add_kernel[grid](embedded, params, B, D, P,
                              BLOCK_B=BLOCK_B, BLOCK_D=BLOCK_D)
        return embedded
