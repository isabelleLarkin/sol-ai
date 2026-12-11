import torch
import torch.nn as nn


# our current vocab has 9 tokens
VOCAB_SIZE = 9

# each token will be represented by a vector of 16 numbers
EMBEDDING_DIM = 16


# create the embedding layer
embedding = nn.Embedding(
	num_embeddings=VOCAB_SIZE,
	embedding_dim=EMBEDDING_DIM
)


# our example sentence:
# "I love math." -> [2, 6, 7]

token_ids = torch.tensor([2, 6, 7])


# convert token ids into vectors
vectors = embedding(token_ids)


print("Token IDs:")
print(token_ids)

print("\nEmbedding vectors:")
print(vectors)

print("\nShape:")
print(vectors.shape)
