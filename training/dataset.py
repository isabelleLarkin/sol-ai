import torch
from torch.utils.data import Dataset

from tokenizer.tokenizer import Tokenizer


class TextDataset(Dataset):

	def __init__(
		self,
		texts,
		tokenizer,
		sequence_length
	):

		self.sequence_length = sequence_length
		self.tokenizer = tokenizer

		# build vocab from our training text
		tokenizer.build_vocabulary(texts)

		# store input/target pairs
		self.examples = []

		for text in texts:

			token_ids = tokenizer.encode(text)

			# need sequence_length + 1 tokens because target is shifted by one
			if len(token_ids) >= sequence_length + 1:

				x = torch.tensor(
					token_ids[:sequence_length],
					dtype = torch.long
				)

				y = torch.tensor(
					token_ids[1:sequence_length + 1],
					dtype = torch.long
				)

				self.examples.append((x, y))


	def __len__(self):

		return len(self.examples)


	def __getitem__(self, index):

		return self.examples[index]


# training text

training_text = [
	"I am Sol.",
	"I am learning.",
	"I love math.",
	"I love science.",
	"I am a computer program.",
	"Math is interesting.",
	"Science is interesting.",
	"I am learning math.",
	"I am learning science."
]


# create tokenizer

tokenizer = Tokenizer()


# create dataset

SEQUENCE_LENGTH = 5

dataset = TextDataset(
	training_text,
	tokenizer,
	SEQUENCE_LENGTH
)


print("Vocabulary size:")
print(len(tokenizer.token_to_id))


print("\nNumber of training examples:")
print(len(dataset))


# show examples

for i in range(len(dataset)):

	x, y = dataset[i]

	print("\nExample", i)

	print("Input IDs:")
	print(x)

	print("Target IDs:")
	print(y)

	print("Input text:")
	print(tokenizer.decode(x.tolist()))

	print("Target text:")
	print(tokenizer.decode(y.tolist()))
