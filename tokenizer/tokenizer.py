import re
import json


class Tokenizer:

	def __init__(self):
		self.token_to_id = {
			"<PAD>": 0,
			"<UNK>": 1,
			"<BOS>": 2,
			"<EOS>": 3,
		}

		self.id_to_token = {
			0: "<PAD>",
			1: "<UNK>",
			2: "<BOS>",
			3: "<EOS>",
		}


	def tokenize(self, text):

		# separate punctuation from words
		text = re.sub(
			r"([.!?,;:])",
			r" \1 ",
			text
		)

		tokens = text.strip().split()

		return tokens


	def build_vocabulary(self, texts):

		for text in texts:

			tokens = self.tokenize(text)

			for token in tokens:

				if token not in self.token_to_id:

					token_id = len(self.token_to_id)

					self.token_to_id[token] = token_id
					self.id_to_token[token_id] = token


	def encode(
		self,
		text,
		add_special_tokens = True
	):

		tokens = self.tokenize(text)

		if add_special_tokens:
			tokens = ["<BOS>"] + tokens + ["<EOS>"]

		ids = []

		for token in tokens:

			token_id = self.token_to_id.get(
				token,
				self.token_to_id["<UNK>"]
			)

			ids.append(token_id)

		return ids


	def decode(self, ids):

		tokens = []

		for token_id in ids:

			token = self.id_to_token.get(
				token_id,
				"<UNK>"
			)

			if token not in ["<BOS>", "<EOS>", "<PAD>"]:
				tokens.append(token)

		text = " ".join(tokens)

		# remove spaces before punctuation
		text = re.sub(
			r"\s+([.!?,;:])",
			r"\1",
			text
		)

		return text


	def save(self, path):

		with open(path, "w") as file:

			json.dump(
				self.token_to_id,
				file,
				indent = 2
			)


	def load(self, path):
	
		with open(path, "r") as file:

			self.token_to_id = json.load(file)

		self.id_to_token = {
			int(token_id): token
			for token, token_id
			in self.token_to_id.items()
		}


# test

if __name__ == "__main__":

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


	tokenizer = Tokenizer()

	tokenizer.build_vocabulary(
		training_text
	)


	print("Vocabulary:")
	print(tokenizer.token_to_id)


	text = "I love math."

	encoded = tokenizer.encode(text)

	decoded = tokenizer.decode(encoded)


	print("\nOriginal:")
	print(text)

	print("\nEncoded:")
	print(encoded)

	print("\nDecoded:")
	print(decoded)

	print("\nVocabulary size:")
	print(len(tokenizer.token_to_id))
