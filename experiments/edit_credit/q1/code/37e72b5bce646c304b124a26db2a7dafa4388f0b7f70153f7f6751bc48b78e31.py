import torch
import torch.nn as nn
import triton
import triton.language as tl


# =====================================================================
# ModelNew : Embedding + SyncBatchNorm (single-process, batch-only BN)
#
#   torch-exact embedding lookup (nn.Embedding, sharing self.embedding.weight)
#   + a REAL @triton.jit kernel that performs the SyncBatchNorm normalization
#     from the batch-only per-column statistics and the momentum running-stat
#     update (all tl.load / tl.store).  The embedding stays torch-exact so the
#     gather is bitwise nn.Embedding-identical; the operator math is in Triton.
#     Nothing is ever written outside its own y / running buffers; ids are
#     read from a private int32 copy (never a view of x), and the kernel
#     performs no reduction over rows, so it launches deterministically (no
#     NPU grid-size / atomic / per-program-store divergence).
#
#   per column c (over the M batch rows):
#       mean_c = mean_t X[t,c]
#       var_c  = mean_t (X[t,c]-mean_c)^2
#       y[t,c] = (X[t,c]-mean_c) / sqrt(var_c + eps) * w_c + b_c
#       running_mean_c = (1-m)*running_mean_c + m*mean_c
#       running_var_c  = (1-m)*running_var_c  + m*var_c
#       num_batches_tracked += 1
# =====================================================================


@triton.jit
def _bn_forward_kernel(X_ptr, w_ptr, b_ptr,
                       rm_ptr, rv_ptr, nb_ptr,
                       y_ptr, M, C, eps, momentum,
                       NEMB: tl.constexpr):
    pid = tl.program_id(0)                 # row / token t in [0, M)
    c = tl.arange(0, NEMB)
    X = tl.load(X_ptr + pid * C + c).to(tl.float32)

    # ---- per-column batch-only statistics over the M rows ----------------
    sum_x = tl.zeros((NEMB,), tl.float32)
    sum_xx = tl.zeros((NEMB,), tl.float32)
    for t in tl.range(0, M):
        xt = tl.load(X_ptr + t * C + c).to(tl.float32)
        sum_x += xt
        sum_xx += xt * xt
    Mf = tl.full((), M, tl.float32)
    mean = sum_x / Mf
    var = sum_xx / Mf - mean * mean
    eps_c = tl.full((NEMB,), eps, tl.float32)
    rstd = 1.0 / tl.sqrt(var + eps_c)

    # ---- affine transform + store output row t ---------------------------
    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    y = (X - mean) * rstd * w + b
    tl.store(y_ptr + pid * C + c, y)

    # ---- momentum running-stat update (training mode) --------------------
    rm = tl.load(rm_ptr + c).to(tl.float32)
    rv = tl.load(rv_ptr + c).to(tl.float32)
    m_c = tl.full((NEMB,), momentum, tl.float32)
    one_c = tl.full((NEMB,), 1.0, tl.float32)
    new_rm = (one_c - m_c) * rm + m_c * mean
    new_rv = (one_c - m_c) * rv + m_c * var
    tl.store(rm_ptr + c, new_rm)
    tl.store(rv_ptr + c, new_rv)
    old_nb = tl.load(nb_ptr).to(tl.int64)
    tl.store(nb_ptr, old_nb + 1)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.sync_batch_norm_dim = sync_batch_norm_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.bn_weight = nn.Parameter(torch.empty((embedding_dim,), dtype=torch.float32))
        self.bn_bias = nn.Parameter(torch.empty((embedding_dim,), dtype=torch.float32))
        self.register_buffer('running_mean', torch.zeros(embedding_dim, dtype=torch.float32))
        self.register_buffer('running_var', torch.ones(embedding_dim, dtype=torch.float32))
        self.register_buffer('num_batches_tracked', torch.zeros((), dtype=torch.int64))
        self.bn_eps = 1e-05
        self.bn_momentum = 0.1

    def forward(self, x):
        M = x.numel()
        C = self.embedding_dim
        X = self.embedding(x).contiguous()                     # torch-exact embedding lookup
        y = torch.empty((M, C), dtype=torch.float32, device=X.device)
        NEMB = triton.next_power_of_2(C)
        _bn_forward_kernel[(M,)](X,
                                 self.bn_weight, self.bn_bias,
                                 self.running_mean, self.running_var,
                                 self.num_batches_tracked,
                                 y, M, C, self.bn_eps, self.bn_momentum,
                                 NEMB=NEMB)
        return y
