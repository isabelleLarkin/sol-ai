import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):

	def __init__(self, embedding_dim, num_heads):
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

		Q = self.query(x)
		K = self.key(x)
		V = self.value(x)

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

		Q = Q.transpose(1, 2)
		K = K.transpose(1, 2)
		V = V.transpose(1, 2)

		scores = Q @ K.transpose(-2, -1)

		scores = scores / math.sqrt(
			self.head_dim
		)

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

		attention_weights = torch.softmax(
			scores,
			dim = -1
		)

		output = attention_weights @ V

		output = output.transpose(1, 2)

		output = output.contiguous().view(
			batch_size,
			sequence_length,
			self.embedding_dim
		)

		return self.output_projection(output)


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

	def __init__(self, embedding_dim, num_heads):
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

		x = x + self.attention(
			self.norm1(x)
		)

		x = x + self.feed_forward(
			self.norm2(x)
		)

		return x


class SolModel(nn.Module):

	def __init__(
		self,
		vocab_size,
		max_sequence_length,
		embedding_dim = 16,
		num_heads = 4,
		num_layers = 1
	):

		super().__init__()

		self.token_embedding = nn.Embedding(
			vocab_size,
			embedding_dim
		)

		self.position_embedding = nn.Embedding(
			max_sequence_length,
			embedding_dim
		)

		self.transformer_blocks = nn.ModuleList(
			[
				TransformerBlock(
					embedding_dim,
					num_heads
				)
				for _ in range(num_layers)
			]
		)

		self.output_layer = nn.Linear(
			embedding_dim,
			vocab_size
		)

	def forward(self, token_ids):

		batch_size, sequence_length = token_ids.shape

		positions = torch.arange(
			sequence_length,
			device = token_ids.device
		)

		token_vectors = self.token_embedding(
			token_ids
		)

		position_vectors = self.position_embedding(
			positions
		)

		x = token_vectors + position_vectors

		for block in self.transformer_blocks:
			x = block(x)

		logits = self.output_layer(x)

		return logits


# test

VOCAB_SIZE = 9
MAX_SEQUENCE_LENGTH = 32

model = SolModel(
	vocab_size = VOCAB_SIZE,
	max_sequence_length = MAX_SEQUENCE_LENGTH
)

token_ids = torch.tensor([
	[2, 6, 7]
])

logits = model(token_ids)

print("Input:")
print(token_ids)

print("\nInput shape:")
print(token_ids.shape)

print("\nLogits shape:")
print(logits.shape)

print("\nTotal parameters:")
print(sum(p.numel() for p in model.parameters()))
