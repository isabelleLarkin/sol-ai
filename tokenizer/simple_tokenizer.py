class SimpleTokenizer:
	def __init__(self, text):
		# find every unique word/character in our training text
		tokens = sorted(set(text.split()))

		# special tokens
		self.token_to_id = {
			"<PAD>": 0,
			"<UNK>": 1,
		}

		# give every token a unique number
		for token in tokens:
			if token not in self.token_to_id:
				self.token_to_id[token] = len(self.token_to_id)

		# reverse dictionary
		self.id_to_token = {
			id_: token
			for token, id_ in self.token_to_id.items()
		}

	def encode(self, text):
		"""Convert text into token IDs."""
		tokens = text.split()

		return [
			self.token_to_id.get(token, self.token_to_id["<UNK>"])
			for token in tokens
		]

	def decode(self, token_ids):
		"""Convert token IDs back into text."""
		return " ".join(
			self.id_to_token.get(id_, "<UNK>")
			for id_ in token_ids
		)


# tiny test dataset
text = """
I am Sol.
I am learning.
I love math.
I love science.
"""

tokenizer = SimpleTokenizer(text)

print("Vocabulary:")
print(tokenizer.token_to_id)

sentence = "I love math."

encoded = tokenizer.encode(sentence)

print("\nEncoded:")
print(encoded)

decoded = tokenizer.decode(encoded)

print("\nDecoded:")
print(decoded)

	
