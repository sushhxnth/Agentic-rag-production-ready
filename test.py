import google.generativeai as genai

vec = embed_texts(["test"])[0]
print(len(vec))