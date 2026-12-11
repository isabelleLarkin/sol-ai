import torch
import torch.nn as nn


class LanguageModelHead(nn.Module):

	def __init__(
		self,
		embedding_dim,
		vocab_size
	):
		super().__init__()

		self.output_layer = nn.Linear(
			embedding_dim,
			vocab_size
		)


	def forward(self, x):

		return self.output_layer(x)


# test

VOCAB_SIZE = 9
EMBEDDING_DIM = 16

BATCH_SIZE = 1
SEQUENCE_LENGTH = 3


# pretend this came from transformer block

x = torch.randn(
	BATCH_SIZE,
	SEQUENCE_LENGTH,
	EMBEDDING_DIM
)


model_head = LanguageModelHead(
	EMBEDDING_DIM,
	VOCAB_SIZE
)


logits = model_head(x)


print("Input shape:")
print(x.shape)

print("\nLogits shape:")
print(logits.shape)

print("\nLogits:")
print(logits)


# convert logits to probabilities

probabilities = torch.softmax(
	logits,
	dim = -1
)


print("\nProbabilities:")
print(probabilities)

print("\nProbability sums:")
print(probabilities.sum(dim=-1))
