# Visualize-Attention-Weights
Important info:
- Query (Q): What information am I looking for?
- Key (K): What information does each token represent for matching?
- Value (V): What information does each token contribute?

The attention formula is:
        Attention(Q,K,V)=softmax({QK^T}/{sqrt{d_k}})V
