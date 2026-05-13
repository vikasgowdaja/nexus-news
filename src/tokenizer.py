from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
text = "Zomato delivers food"
tokens = tokenizer.tokenize(text)
ids = tokenizer.encode(text)
print("Tokens:", tokens) # ['zomato', 'delivers', 'food']
print("IDs:", ids) # [101, 29614, 18058, 2833, 102]
# Convert back
decoded = tokenizer.decode(ids)
print("Decoded:", decoded) # [CLS] zomato delivers food [SEP]