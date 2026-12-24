import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    weight_ptr,
    index_ptr,
    out_ptr,
    embedding_dim,
    out_rows,
    is_stack,
    BLOCK: tl.constexpr,
):
    idx = tl.load(index_ptr).to(tl.int32)
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0)
    if is_stack:
        # stack: out shape [N, 1, D], row 0
        tl.store(out_ptr + cols, vals, mask=mask)
    else:
        # cat: out shape [N, D], row idx_in_batch = 0
        tl.store(out_ptr + cols, vals, mask=mask)


@triton.jit
def _embedding_gather_kernel_general(
    weight_ptr,
    index_ptr,
    out_ptr,
    embedding_dim,
    out_rows,
    is_stack,
    BLOCK: tl.constexpr,
):
    # Each program handles one index in the input list.
    pid = tl.program_id(0)
    idx = tl.load(index_ptr + pid).to(tl.int32)
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0)
    if is_stack:
        # out shape [N, 1, D]; element (pid, 0, c) at pid * (1 * D) + c
        tl.store(out_ptr + pid * embedding_dim + cols, vals, mask=mask)
    else:
        # out shape [N, D]; element (pid, c) at pid * D + c
        tl.store(out_ptr + pid * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.inputs = inputs
        self.weight = torch.randn(num_embeddings, embedding_dim, dtype=torch.float32)

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        D = self.embedding_dim
        is_stack = self.inputs == "stack"
        if is_stack:
            out = torch.empty((n, 1, D), dtype=self.weight.dtype, device=self.weight.device)
        else:
            out = torch.empty((n, D), dtype=self.weight.dtype, device=self.weight.device)
        BLOCK = triton.next_power_of_2(D)
        _embedding_gather_kernel_general[(n,)](
            self.weight,
            x,
            out,
            D,
            n,
            is_stack,
            BLOCK=BLOCK,
        )
        return out
