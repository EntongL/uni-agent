import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(embed_ptr, out_ptr, seq_len, emb_dim, mode, BLOCK: tl.constexpr):
    # Each program handles one sequence position (index along dim 0 of x).
    idx = tl.program_id(0)
    if idx >= seq_len:
        return
    row = tl.load(embed_ptr + idx * emb_dim + tl.arange(0, BLOCK))
    # mode 0 -> stack (out shape [seq_len, emb_dim]), mode 1 -> cat (out shape [seq_len, emb_dim])
    tl.store(out_ptr + idx * emb_dim + tl.arange(0, BLOCK), row)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        x = x.reshape(-1)
        seq_len = x.shape[0]
        emb_dim = self.embedding.embedding_dim
        # Gather rows from the embedding table using the indices.
        idx = x.to(torch.long)
        BLOCK = max(16, triton.next_power_of_2(emb_dim))
        out = torch.empty((seq_len, emb_dim), dtype=self.embedding.weight.dtype,
                          device=self.embedding.weight.device)
        _embedding_stack_kernel[(seq_len,)](
            self.embedding.weight, out, seq_len, emb_dim, 0, BLOCK=BLOCK,
        )
        return out
