import torch
import torch.nn as nn
import math


# configuration

EMBEDDING_DIM = 16

# example input

# three tokens, each represented by 16 numbers

x = torch.randn(3, EMBEDDING_DIM)


# create query, key, value transformations

W_Q = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)
W_K = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)
W_V = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)


Q = W_Q(x)
K = W_K(x)
V = W_V(x)


print("Input shape:")
print(x.shape)

print("\nQuery shape:")
print(Q.shape)

print("\nKey shape:")
print(K.shape)

print("\nValue shape:")
print(V.shape)


# calculate attention scores

scores = Q @ K.T

print("\nAttention score shape:")
print(scores.shape)

print("\nAttention scores:")
print(scores)


# scale the scores

scores = scores / math.sqrt(EMBEDDING_DIM)


# causal mask
# prevent each token from looking at future tokens

mask = torch.tril(
	torch.ones(
		x.size(0),
		x.size(0)
	)
)

scores = scores.masked_fill(
	mask == 0,
	float("-inf")
)


print("\nMasked attention scores:")
print(scores)


# convert scores into probabilities

attention_weights = torch.softmax(
	scores,
	dim = -1
)

print("\nMasked attention weights:")
print(attention_weights)

print("\nAttention weight row sums:")
print(attention_weights.sum(dim=-1))


# combine info

output = attention_weights @ V

print("\nOutput shape:")
print(output.shape)
