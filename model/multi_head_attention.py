import torch
import torch.nn as nn
import math


# configuration

EMBEDDING_DIM = 16
NUM_HEADS = 4
HEAD_DIM = EMBEDDING_DIM // NUM_HEADS


# example input
# 3 tokens, each represented by a 16-dim vector

x = torch.randn(3, EMBEDDING_DIM)


# create projections

W_Q = nn.Linear(
	EMBEDDING_DIM,
	EMBEDDING_DIM
)

W_K = nn.Linear(
	EMBEDDING_DIM,
	EMBEDDING_DIM
)

W_V = nn.Linear(
	EMBEDDING_DIM,
	EMBEDDING_DIM
)

Q = W_Q(x)
K = W_K(x)
V = W_V(x)


# split into attention heads

Q = Q.view(
	x.size(0),
	NUM_HEADS,
	HEAD_DIM
)

K = K.view(
	x.size(0),
	NUM_HEADS,
	HEAD_DIM
)

V = V.view(
	x.size(0),
	NUM_HEADS,
	HEAD_DIM
)


# move heads to 1st dimension

Q = Q.transpose(0, 1)
K = K.transpose(0, 1)
V = V.transpose(0, 1)


print("Q shape:")
print(Q.shape)

print("\nK shape:")
print(K.shape)

print("\nV shape:")
print(V.shape)


# attention scores

scores = Q @ K.transpose(-2, -1)

scores = scores / math.sqrt(HEAD_DIM)


print("\nAttention score shape:")
print(scores.shape)


# causal mask

sequence_length = x.size(0)

mask = torch.tril(
	torch.ones(
		sequence_length,
		sequence_length
	)
)

scores = scores.masked_fill(
	mask == 0,
	float("-inf")
)


# attention weights

attention_weights = torch.softmax(
	scores,
	dim = -1
)


print("\nAttention weights shape:")
print(attention_weights.shape)

print("\nAttention weights:")
print(attention_weights)


# weighted values

head_outputs = attention_weights @ V


print("\nHead outputs shape:")
print(head_outputs.shape)


# combine heads

head_outputs = head_outputs.transpose(0, 1)

combined = head_outputs.contiguous().view(
	sequence_length,
	EMBEDDING_DIM
)


print("\nCombined output shape:")
print(combined.shape)
