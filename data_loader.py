import google.generativeai as genai
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
import os
from google.generativeai import embed_content


load_dotenv()

genai.configure(api_key=os.getenv("AIzaSyB2pxu0iyokegaOVZm1GN3Hmqf18-BH_MM"))

EMBED_MODEL = "models/text-embedding-001"
EMBED_DIM = 768

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks


def embed_texts(texts, batch_size=20):
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]

        result = genai.embed_content(
            model=EMBED_MODEL,
            content=batch
        )

        embeddings = result.get("embedding") or result.get("embeddings")
        all_embeddings.extend(embeddings)

    return all_embeddings