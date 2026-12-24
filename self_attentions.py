import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Three tokens, each represented by 4 numbers
X = np.array([
    [1, 0, 1, 0],
    [0, 2, 0, 2],
    [1, 1, 1, 1]
], dtype=float)

# Weight matrices
np.random.seed(42)
Wq = np.random.rand(4, 3)
Wk = np.random.rand(4, 3)
Wv = np.random.rand(4, 3)

# Calculate Query, Key, Value
Q = X @ Wq
K = X @ Wk
V = X @ Wv

# Calculate attention scores
scores = Q @ K.T

# Scale scores
scores = scores / np.sqrt(K.shape[1])

# Softmax function
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
attention_weights = softmax(scores)

# Calculate final attention output
output = attention_weights @ V

print("Query:\n", Q)
print("\nKey:\n", K)
print("\nValue:\n", V)
print("\nAttention Weights:\n", attention_weights)
print("\nFinal Output:\n", output)



tokens = ["The", "Cat", "Sleeps"]
plt.figure(figsize=(7, 5))
sns.heatmap(
    attention_weights,
    annot=True,
    cmap="Blues",
    xticklabels=tokens,
    yticklabels=tokens
)

plt.xlabel("Tokens receiving attention")
plt.ylabel("Tokens paying attention")
plt.title("Self Attention Heatmap")
plt.show()