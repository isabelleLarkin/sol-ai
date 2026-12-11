import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):

	def __init__(
		self,
		embedding_dim,
		num_heads
	):
		super().__init__()

		assert embedding_dim % num_heads == 0

		self.embedding_dim = embedding_dim
		self.num_heads = num_heads
		self.head_dim = embedding_dim // num_heads

		self.query = nn.Linear(
			embedding_dim,
			embedding_dim
		)

		self.key = nn.Linear(
			embedding_dim,
			embedding_dim
		)

		self.value = nn.Linear(
			embedding_dim,
			embedding_dim
		)

		self.output_projection = nn.Linear(
			embedding_dim,
			embedding_dim
		)


	def forward(self, x):

		batch_size, sequence_length, _ = x.shape

		# create Q, K, V
		Q = self.query(x)
		K = self.key(x)
		V = self.value(x)

		# split into heads
		Q = Q.view(
			batch_size,
			sequence_length,
			self.num_heads,
			self.head_dim
		)

		K = K.view(
			batch_size,
			sequence_length,
			self.num_heads,
			self.head_dim
		)

		V = V.view(
			batch_size,
			sequence_length,
			self.num_heads,
			self.head_dim
		)

		# move heads before sequence dimension
		Q = Q.transpose(1, 2)
		K = K.transpose(1, 2)
		V = V.transpose(1, 2)

		# attention scores
		scores = Q @ K.transpose(-2, -1)

		scores = scores / math.sqrt(
			self.head_dim
		)

		# causal mask
		mask = torch.tril(
			torch.ones(
				sequence_length,
				sequence_length,
				device = x.device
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

		# weighted values
		output = attention_weights @ V

		# put sequence dimension before heads
		output = output.transpose(1, 2)

		# combine heads
		output = output.contiguous().view(
			batch_size,
			sequence_length,
			self.embedding_dim
		)

		# final projection
		output = self.output_projection(output)

		return output


class FeedForward(nn.Module):

	def __init__(self, embedding_dim):

		super().__init__()

		self.network = nn.Sequential(

			nn.Linear(
				embedding_dim,
				embedding_dim * 4
			),

			nn.GELU(),

			nn.Linear(
				embedding_dim * 4,
				embedding_dim
			)
		)


	def forward(self, x):

		return self.network(x)


class TransformerBlock(nn.Module):

	def __init__(
		self,
		embedding_dim,
		num_heads
	):
		super().__init__()

		self.attention = MultiHeadAttention(
			embedding_dim,
			num_heads
		)

		self.feed_forward = FeedForward(
			embedding_dim
		)

		self.norm1 = nn.LayerNorm(
			embedding_dim
		)

		self.norm2 = nn.LayerNorm(
			embedding_dim
		)


	def forward(self, x):

		# attention + residual connection
		x = x + self.attention(
			self.norm1(x)
		)

		# feed-forward + residual connection
		x = x + self.feed_forward(
			self.norm2(x)
		)

		return x


# test the transformer block

BATCH_SIZE = 1
SEQUENCE_LENGTH = 3
EMBEDDING_DIM = 16
NUM_HEADS = 4


x = torch.randn(
	BATCH_SIZE,
	SEQUENCE_LENGTH,
	EMBEDDING_DIM
)


block = TransformerBlock(
	EMBEDDING_DIM,
	NUM_HEADS
)


output = block(x)


print("Input shape:")
print(x.shape)

print("\nOutput shape:")
print(output.shape)
