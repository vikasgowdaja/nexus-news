from transformers import pipeline

sa=pipeline("sentiment-analysis")
print(sa("This food qualityy is excellent!"))

ner=pipeline("ner",aggregation_strategy="simple")
print(ner("Infosys is based in Bengaluru,Karnataka."))

qa=pipeline("question-answering")
context="Python  was created by Guido van Tossum in 1991.It is widely used in AI"
print(qa(question="Who created python",context=context))

summ=pipeline("summarization")
long_text="Generative AI refers to AI Systems that can generate new content..." * 5
print(summ(long_text,max_length=60,min_length=20))