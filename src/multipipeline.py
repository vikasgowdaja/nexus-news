from transformers import pipeline
# Sentiment Analysis
sa = pipeline("sentiment-analysis")
print(sa("This workshop is excellent!"))
# Named Entity Recognition
ner = pipeline("ner", grouped_entities=True)
print(ner("Infosys is based in Bengaluru, Karnataka."))
# Question Answering
qa = pipeline("question-answering")
context = "Python was created by Guido van Rossum in 1991. It is widely used in AI."
print(qa(question="Who created Python?", context=context))
# Text Summarisation
summ = pipeline("summarization")
long_text = "Generative AI refers to AI systems that can generate new content... "* 5
print(summ(long_text, max_length=60, min_length=20))