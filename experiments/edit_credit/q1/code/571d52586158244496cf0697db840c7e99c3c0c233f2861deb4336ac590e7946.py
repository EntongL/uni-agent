import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_add_params_kernel(
    emb_ptr, idx_ptr, out_ptr,
    p1_ptr, p2_ptr, p3_ptr, p4_ptr, p5_ptr, p6_ptr, p7_ptr, p8_ptr,
    N, E,
    HAS_P1: tl.constexpr, HAS_P2: tl.constexpr, HAS_P3: tl.constexpr,
    HAS_P4: tl.constexpr, HAS_P5: tl.constexpr, HAS_P6: tl.constexpr,
    HAS_P7: tl.constexpr, HAS_P8: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    mask = offs_e < E
    row = tl.load(idx_ptr + pid_n)
    acc = tl.load(emb_ptr + row * E + offs_e, mask=mask)
    if HAS_P1:
        acc = acc + tl.load(p1_ptr + offs_e, mask=mask)
    if HAS_P2:
        acc = acc + tl.load(p2_ptr + offs_e, mask=mask)
    if HAS_P3:
        acc = acc + tl.load(p3_ptr + offs_e, mask=mask)
    if HAS_P4:
        acc = acc + tl.load(p4_ptr + offs_e, mask=mask)
    if HAS_P5:
        acc = acc + tl.load(p5_ptr + offs_e, mask=mask)
    if HAS_P6:
        acc = acc + tl.load(p6_ptr + offs_e, mask=mask)
    if HAS_P7:
        acc = acc + tl.load(p7_ptr + offs_e, mask=mask)
    if HAS_P8:
        acc = acc + tl.load(p8_ptr + offs_e, mask=mask)
    tl.store(out_ptr + pid_n * E + offs_e, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.param_dict = nn.ParameterDict(param_dict)

    def forward(self, x):
        N = x.shape[0]
        E = self.embedding_dim
        out = torch.empty((N, E), device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_E = triton.next_power_of_2(E)
        names = list(self.param_dict.keys())
        pargs = [out] * 8
        flags = [False] * 8
        pargs[0] = self.param_dict[names[0]]; flags[0] = True
        if len(names) > 1:
            pargs[1] = self.param_dict[names[1]]; flags[1] = True
        if len(names) > 2:
            pargs[2] = self.param_dict[names[2]]; flags[2] = True
        if len(names) > 3:
            pargs[3] = self.param_dict[names[3]]; flags[3] = True
        if len(names) > 4:
            pargs[4] = self.param_dict[names[4]]; flags[4] = True
        if len(names) > 5:
            pargs[5] = self.param_dict[names[5]]; flags[5] = True
        if len(names) > 6:
            pargs[6] = self.param_dict[names[6]]; flags[6] = True
        if len(names) > 7:
            pargs[7] = self.param_dict[names[7]]; flags[7] = True
        _embed_add_params_kernel[(N,)](
            self.embedding.weight, x, out,
            pargs[0], pargs[1], pargs[2], pargs[3],
            pargs[4], pargs[5], pargs[6], pargs[7],
            N, E,
            HAS_P1=flags[0], HAS_P2=flags[1], HAS_P3=flags[2], HAS_P4=flags[3],
            HAS_P5=flags[4], HAS_P6=flags[5], HAS_P7=flags[6], HAS_P8=flags[7],
            BLOCK_E=BLOCK_E,
        )
        return out
