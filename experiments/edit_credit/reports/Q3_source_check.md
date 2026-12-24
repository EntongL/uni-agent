部分可用

# Q3 第 0 项｜cudaLLM 题源可行性

抽样种子 `20261224`，分层后冻结 30 题。可参数化 26/30，比例 0.867，95% 区间 [0.703, 0.947]。
CPU 参考原 shape 通过 30/30，缩放 shape 通过 15/30。
与评测池精确重合 0 题，名称近似重合 18 题。

生产 27B checkpoint 已在 cudaLLM 训练集上训练过。若后续用 cudaLLM 做训练题，Q6 必须从原始 Qwen3.8-27B 起步，并在论文中披露。
来源与许可只记录字段，不做判断。

parquet SHA-256 `f1e4cfb3d93087ca608e1cd8dc2322cc8e4af411ed88ca39e5d6f627a7e483fb`，行数 8028，data_source ['ascend_triton']，许可字段存在：False。

| instance_id | 可参数化 | 联动 | init 依赖 shape | CPU 原 | CPU 缩放 | 评测池重合 | 生产评测 episode |
|---|---|---|---|---|---|---|---:|
| cudallm/level1/add_sub | True | False | False | True | False | near | 0 |
| cudallm/level1/diag_embed_baddbmm_add | True | False | False | True | False | near | 0 |
| cudallm/level1/mul_KLDivLoss | True | False | False | True | False | none | 0 |
| cudallm/level1/normalize_sinc | True | False | True | True | True | none | 0 |
| cudallm/level1/meshgrid_arange_maximum | True | False | False | True | False | none | 8 |
| cudallm/level1/log_softmax_cross_entropy | True | False | True | True | True | near | 0 |
| cudallm/level2/relu_GLU | True | True | False | True | False | near | 0 |
| cudallm/level2/Bilinear_SELU | True | False | True | True | True | none | 0 |
| cudallm/level2/mean_KLDivLoss | True | False | False | True | False | none | 0 |
| cudallm/level2/BatchNorm2d_hardtanh_sum | True | False | True | True | True | near | 0 |
| cudallm/level2/repeat_interleave_argmin | False | False | True | True | False | near | 0 |
| cudallm/level2/index_select_log_softmax | True | False | True | True | True | near | 0 |
| cudallm/level3/mm_fmod | True | False | False | True | False | none | 0 |
| cudallm/level3/log_exp_Conv1d | True | False | True | True | True | none | 0 |
| cudallm/level3/mm_mse_loss | True | False | False | True | False | near | 0 |
| cudallm/level3/einsum_normalize | True | False | True | True | True | near | 0 |
| cudallm/level3/scaled_dot_product_attention_median | False | False | False | True | False | none | 0 |
| cudallm/level3/softmax_multinomial_mm | True | False | True | True | True | near | 0 |
| cudallm/level1/repeat_interleave_GELU | True | False | False | True | False | near | 0 |
| cudallm/level1/linear_clip | True | False | True | True | True | none | 0 |
| cudallm/level1/MSELoss_std | False | False | False | True | False | near | 0 |
| cudallm/level1/neg_norm | True | False | True | True | True | none | 0 |
| cudallm/level1/ReLU_MaxPool2d | True | False | True | True | True | near | 0 |
| cudallm/level1/KLDivLoss_log_softmax_softmax | True | False | False | True | False | near | 0 |
| cudallm/level2/Embedding_eq_3305 | False | False | False | True | False | none | 0 |
| cudallm/level2/add_Linear_kl_div_ones_like | True | False | True | True | True | near | 0 |
| cudallm/level2/Embedding_MSELoss | True | False | True | True | True | near | 16 |
| cudallm/level2/GroupNorm_diag | True | False | True | True | True | near | 0 |
| cudallm/level2/transpose_max | True | True | False | True | False | none | 0 |
| cudallm/level2/mean_softmax_2098 | True | False | True | True | True | near | 0 |
