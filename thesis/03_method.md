# Method: AFHE-Rec

## 3.1 Task
Users $u$ with chronologically ordered histories $S_u$; given $S_u$ and a candidate item $i$, predict a score $s(u,i)$; top-$K$ items form the list.

## 3.2 Evidence streams
- **Semantic** $z_L(i)=\text{Encoder}(x_i)$: frozen sentence encoder on title, category and brand, computed offline [9], [14]. Available for every item including new ones.
- **Sequential** $z_M(u)=\text{Mamba}(S_u)$: item-ID embeddings processed by a selective state-space encoder [4], [13] (pure-PyTorch implementation).
- **Collaborative** $z_G(u,i)=e_u\odot e_i$ from LightGCN on the training graph [8]; $z_G=\mathbf 0$ for items without training edges.

## 3.3 Shared space
Projections $\tilde z_L=P_L(z_L)$ ($P_L$ PCA-initialised and fine-tuned), $\tilde z_M=P_M(z_M)$, $\tilde z_G=P_G(z_G)$ into $\mathbb R^{d_f}$, then unit-normalisation $\hat z$.

## 3.4 Availability features and gate
$c_{u,i}=[\log(1+n_i),\ \log(1+n_u),\ L_u/L_{max},\ I_{cold}]$, where $n_i$ is the item's training interaction count (0 if graph evidence is absent), $n_u$ the user's count, $L_u$ the history length and $I_{cold}$ indicates missing graph evidence.
$$[g_L,g_M,g_G]=\text{Softmax}\big(\text{MLP}_g([\hat z_L\Vert\hat z_M\Vert\hat z_G\Vert c_{u,i}])\big)$$
Inspired by MMoE [17] but applied per candidate to evidence sources.

## 3.5 Fusion and scoring
$$z_F(u,i)=g_L\hat z_L(i)+g_M\hat z_M(u)+g_G\hat z_G(u,i),\qquad s(u,i)=\text{MLP}_s\big([z_F\Vert \hat z_M\odot\hat z_L]\big)$$
(the second input is the *pair term*, see 3.7).

## 3.6 Training
Sampled-softmax cross-entropy: one positive and $n_{neg}$ negatives per instance (one instance per history prefix). Negatives are **stratified**: a segment (head/mid/tail/few) is drawn uniformly, then an item within it [11], so sparse items receive gradient. **Collaborative dropout:** each step, a random fraction of items is treated as cold (graph evidence hidden, $I_{cold}=1$) so the gate learns to rely on other evidence. Cold items never appear in training.

## 3.7 Differences from the proposal (report honestly)
1. **Pair term** $\hat z_M\odot\hat z_L$ added to the scorer input, because $z_M(u)$ and $z_L(i)$ are independent and an additive $z_F$ cannot express user-item matching; the literal variant (`afhe_literal`) is evaluated as an ablation.
2. Unit-normalised vectors are multiplied by the constant $\sqrt{d_f}$ (direction unchanged) for numerically well-scaled inputs.
3. Collaborative dropout is item-level and per step; $z_G$ is a Hadamard product of LightGCN embeddings.
4. Mamba is implemented in pure PyTorch (no custom kernels) for hardware compatibility; this affects speed only.
5. Evaluation uses a leave-one-out protocol with 5 % of items held out as true cold items (Ch. 4).

## 3.8 Complexity
See Ch. 5.7 (parameters, latency per candidate, training time per epoch) {{table}}.
