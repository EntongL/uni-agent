import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    emb_ptr, idx_ptr, out_ptr,
    N, E,
    BLOCK_E: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    mask = offs_e < E
    row = tl.load(idx_ptr + pid_n)
    offs = row * E + offs_e
    vals = tl.load(emb_ptr + offs, mask=mask)
    tl.store(out_ptr + pid_n * E + offs_e, vals, mask=mask)


@triton.jit
def _add_params_kernel(
    out_ptr,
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
    acc = tl.load(out_ptr + pid_n * E + offs_e, mask=mask)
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
        x = x.contiguous()
        N = x.shape[0]
        E = self.embedding_dim
        out = torch.empty((N, E), device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_E = max(16, triton.next_power_of_2(E))

        _embedding_gather_kernel[(N,)](
            self.embedding.weight, x, out, N, E, BLOCK_E=BLOCK_E
        )

        names = list(self.param_dict.keys())
        ptrs = [self.param_dict[n] for n in names]
        flags = [bool(n in names) for n in range(8)]
        for i in range(8):
            if i < len(ptrs):
                ptrs[i] = self.param_dict[names[i]]
            else:
                ptrs[i] = out
        _add_params_kernel[(N,)](
            out,
            ptrs[0], ptrs[1], ptrs[2], ptrs[3],
            ptrs[4], ptrs[5], ptrs[6], ptrs[7],
            N, E,
            HAS_P1=flags[0], HAS_P2=flags[1], HAS_P3=flags[2], HAS_P4=flags[3],
            HAS_P5=flags[4], HAS_P6=flags[5], HAS_P7=flags[6], HAS_P8=flags[7],
            BLOCK_E=BLOCK_E,
        )
        return out
