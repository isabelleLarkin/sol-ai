import torch
import torch.nn as nn


# our current vocabulary
VOCAB_SIZE = 9

# number of numbers representing each token
EMBEDDING_DIM = 16

# max number of tokens Sol can currently handle
MAX_SEQUENCE_LENGTH = 32


# token embedding
token_embedding = nn.Embedding(
	num_embeddings=VOCAB_SIZE,
	embedding_dim=EMBEDDING_DIM
)


# position embedding
position_embedding = nn.Embedding(
	num_embeddings=MAX_SEQUENCE_LENGTH,
	embedding_dim=EMBEDDING_DIM
)


# example:
# "I love math." -> [2, 6, 7]

token_ids = torch.tensor([2, 6, 7])


# create position ids:
# [0, 1, 2]

position_ids = torch.arange(len(token_ids))


# get the embeddings
token_vectors = token_embedding(token_ids)
position_vectors = position_embedding(position_ids)


# combine token info w/ position info
combined_vectors = token_vectors + position_vectors


print("Token IDs:")
print(token_ids)

print("\nPosition IDs:")
print(position_ids)

print("\nToken vectors shape:")
print(token_vectors.shape)

print("\nPosition vectors shape:")
print(position_vectors.shape)

print("\nCombined vectors:")
print(combined_vectors)

print("\nCombined shape:")
print(combined_vectors.shape)
