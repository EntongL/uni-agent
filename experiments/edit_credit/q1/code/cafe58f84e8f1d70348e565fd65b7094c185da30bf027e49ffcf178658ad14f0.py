import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gt_kernel(
    W_ptr,          # *fp32  weight table [N, D]
    X_ptr,          # *int64  indices  [NROWS]
    OUT_ptr,        # *bool   out      [NROWS, D]
    NROWS,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(X_ptr + row)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    vals = tl.load(W_ptr + idx * D + cols, mask=mask)
    out = vals > 0.5
    tl.store(OUT_ptr + row * D + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        # Match the reference's parameter layout so the harness sees identical
        # parameter shapes/dtypes. Values are our own draw; the forward computes
        # the operator on whatever table it is given.
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )
        self._init_weight()

    def _init_weight(self):
        with torch.no_grad():
            self.weight.normal_(mean=0.0, std=1.0)
            if self.padding_idx is not None:
                self.weight[self.padding_idx].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1)
        nrows = flat.numel()
        D = self.embedding_dim
        out = torch.empty((nrows, D), dtype=torch.bool, device=flat.device)
        if nrows > 0:
            BLOCK_D = triton.next_power_of_2(D)
            _emb_gt_kernel[(nrows,)](
                self.weight, flat, out,
                nrows,
                D=D,
                BLOCK_D=BLOCK_D,
            )
        return out.reshape(shape + (D,))
