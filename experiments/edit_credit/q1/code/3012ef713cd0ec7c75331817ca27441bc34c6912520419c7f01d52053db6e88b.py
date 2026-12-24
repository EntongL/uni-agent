import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    x_ptr,          # [N] integer token ids (contiguous)
    weight_ptr,     # [V, D] fp32 embedding table (contiguous)
    out_ptr,        # [N, D] bool output (contiguous)
    N,              # number of tokens
    D,              # embedding dim
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N:
        return
    idx = tl.load(x_ptr + pid)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    vals = tl.load(weight_ptr + idx * D + cols, mask=mask)
    res = vals > 0.5
    tl.store(out_ptr + pid * D + cols, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        # Reproduce nn.Embedding's default weight (uniform(-1,1)) and its
        # padding_idx zeroing exactly, so the lookup matches the reference.
        weight = torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        nn.init.uniform_(weight, -1.0, 1.0)
        if padding_idx is not None:
            weight[padding_idx].zero_()
        # Register as a buffer so model.npu() moves it to the compute device.
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        D = self.embedding_dim
        x_c = x.reshape(-1).contiguous()
        out = torch.empty(N, D, dtype=torch.bool, device=x.device)
        BLOCK_D = triton.next_power_of_2(D)
        _embedding_gt_kernel[(N,)](
            x_c, self.weight, out, N, D, BLOCK_D=BLOCK_D
        )
        return out.view(x.shape + (D,))


def get_inputs():
    x = torch.randint(0, 1000, (16, 128))
    return [x]


def get_init_inputs():
    return [1000, 300, 0]
