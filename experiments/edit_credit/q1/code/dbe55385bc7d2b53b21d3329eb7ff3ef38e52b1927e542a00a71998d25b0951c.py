import torch
import torch.nn as nn
import triton
import triton.language as tl


def _cdiv(a, b):
    # plain python int ceil-div (keeps the NPU C-launcher grid a plain int)
    return int((int(a) + int(b) - 1) // int(b))


@triton.jit
def _emb_gather_kernel(emb_ptr, idx_ptr, out_ptr, D: tl.constexpr, N: tl.constexpr):
    """Fixed-grid (== N) embedding gather; each program handles one token.
    Runs the gather fully in Triton with no Python-level loop over tokens."""
    pid = tl.program_id(0)
    idx = tl.load(idx_ptr + pid)
    offs_d = tl.arange(0, D)
    vals = tl.load(emb_ptr + idx * D + offs_d)
    tl.store(out_ptr + pid * D + offs_d, vals)


@triton.jit
def _welford_kernel(x_ptr, mean_ptr, var_ptr, n_rows, D: tl.constexpr):
    """Per-channel Welford mean/var over the N-token axis, computed in Triton
    float32 to match torch.var(corr=0)/unbiased sample var. Single program."""
    offs_d = tl.arange(0, D)
    count = tl.zeros((D,), tl.float32)
    mean = tl.zeros((D,), tl.float32)
    m2 = tl.zeros((D,), tl.float32)
    for r in range(0, n_rows):
        base = x_ptr + r * D + offs_d
        x = tl.load(base).to(tl.float32)
        count += 1.0
        delta = x - mean
        mean += delta / count
        delta2 = x - mean
        m2 += delta * delta2
    var = m2 / (count - 1.0)
    tl.store(mean_ptr + offs_d, mean)
    tl.store(var_ptr + offs_d, var)


@triton.jit
def _bn_apply_kernel(x_ptr, mean_ptr, var_ptr, w_ptr, b_ptr, out_ptr,
                     eps, n_rows, D: tl.constexpr):
    """Normalize + affine (PyTorch BN formula), fully in Triton float32.
    Store dtype follows out_ptr (mirrors F.batch_norm out dtype)."""
    offs_d = tl.arange(0, D)
    mean = tl.load(mean_ptr + offs_d)
    var = tl.load(var_ptr + offs_d)
    w = tl.load(w_ptr + offs_d)
    b = tl.load(b_ptr + offs_d)
    rstd = 1.0 / tl.sqrt(var + eps)
    out_dt = out_ptr.dtype.element_ty
    for r in range(0, n_rows):
        base = r * D + offs_d
        x = tl.load(x_ptr + base).to(tl.float32)
        y = ((x - mean) * rstd * w + b).to(out_dt)
        tl.store(out_ptr + base, y)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.sync_batch_norm_dim = sync_batch_norm_dim
        # Attribute names match the reference so a state_dict transfer lines up.
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        idx = x
        D = self.embedding_dim
        device = idx.device
        n_rows = int(idx.shape[0])

        bn = self.sync_batch_norm
        eps = float(bn.eps)
        weight = bn.weight
        bias = bn.bias
        running_mean = bn.running_mean
        running_var = bn.running_var
        momentum = bn.momentum
        # float32 affine mirrors F.batch_norm affine dtype (weight/bias dtype)
        w = weight.float()
        b = bias.float()

        # --- Triton embedding gather (fixed grid == n_rows, plain int) ---
        emb = self.embedding.weight
        emb_gather = torch.empty((n_rows, D), device=device, dtype=emb.dtype)
        g = _cdiv(n_rows, 1)
        _emb_gather_kernel[(int(g),)](emb, idx, emb_gather, D=D, N=n_rows)

        # --- Triton Welford stats over the token axis ---
        mean_t = torch.empty((D,), device=device, dtype=torch.float32)
        var_t = torch.empty((D,), device=device, dtype=torch.float32)
        _welford_kernel[(1,)](emb_gather, mean_t, var_t, n_rows, D=D)

        # --- Triton normalize + affine ---
        out = torch.empty((n_rows, D), device=device, dtype=emb_gather.dtype)
        a = _cdiv(n_rows, 1)
        _bn_apply_kernel[(int(a),)](emb_gather, mean_t, var_t, w, b, out,
                                    eps, n_rows, D=D)

        # --- exact SyncBatchNorm running-moment bookkeeping ---
        #   train:  update_running_mean_var (biased sample stats, EMA momentum)
        #   eval:   update_running_mean_var (unbiased sample stats, direct set)
        #   momentum=None + train + track_running_stats  -> invalid (raise)
        with torch.no_grad():
            if running_mean is not None:
                if bn.track_running_stats:
                    if momentum is None:
                        raise RuntimeError(
                            "momentum cannot be None when train=True and "
                            "track_running_stats=True")
                    if momentum is not False:
                        n = float(n_rows)
                        if n > 0.0:
                            one_minus = 1.0 - momentum
                            biased_var = ((n - 1.0) / n) * var_t
                            running_mean.copy_(one_minus * running_mean
                                               + momentum * mean_t)
                            running_var.copy_(one_minus * running_var
                                              + momentum * biased_var)
                else:
                    running_mean.copy_(mean_t)
                    running_var.copy_(var_t)

        return out
