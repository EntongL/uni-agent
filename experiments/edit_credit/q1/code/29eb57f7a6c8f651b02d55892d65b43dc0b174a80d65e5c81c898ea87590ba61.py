import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_params_kernel(
    idx_ptr,
    weight_ptr,
    p1_ptr,
    p2_ptr,
    out_ptr,
    N,
    D,
    NUM_PARAMS,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D

    idx = tl.load(idx_ptr + row)
    wptr = weight_ptr + idx * D + cols
    acc = tl.load(wptr, mask=mask)

    for k in tl.static_range(NUM_PARAMS):
        if k == 0:
            v = tl.load(p1_ptr + cols, mask=mask)
        elif k == 1:
            v = tl.load(p2_ptr + cols, mask=mask)
        else:
            v = tl.load(p1_ptr + cols, mask=mask)
        acc += v

    optr = out_ptr + row * D + cols
    tl.store(optr, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, param_dict):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self._weight = torch.nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )
        self._p1 = torch.nn.Parameter(
            torch.empty(embedding_dim, dtype=torch.float32)
        )
        self._p2 = torch.nn.Parameter(
            torch.empty(embedding_dim, dtype=torch.float32)
        )
        self._num_params = 0
        self._params = []
        self._load_params(param_dict)

    def _load_params(self, param_dict):
        items = list(param_dict.items())
        self._num_params = len(items)
        self._params = []
        for i, (name, p) in enumerate(items):
            val = p.detach().clone().float()
            self._params.append(val)
            if i == 0:
                self._p1.data.copy_(val.reshape(-1))
            elif i == 1:
                self._p2.data.copy_(val.reshape(-1))

    def forward(self, x):
        x = x.long()
        D = self.embedding_dim
        N = x.numel()
        out = torch.empty((N, D), dtype=torch.float32, device=x.device)
        if N == 0:
            return out
        BLOCK_D = max(1, triton.next_power_of_2(D))
        _emb_params_kernel[(N,)](
            x, self._weight, self._p1, self._p2, out, N, D, self._num_params,
            BLOCK_D=BLOCK_D,
        )
        return out
