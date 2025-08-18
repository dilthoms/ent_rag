# -*- coding: utf-8 -*-
# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: title,-all
#     custom_cell_magics: kql
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.11.2
#   kernelspec:
#     display_name: rag_venv
#     language: python
#     name: rag_venv
# ---

# %%
# %load_ext autoreload
# %autoreload 2
# %autosave 60

# %%
import docling
import json
from pathlib import Path
from docling_core.types.doc import DoclingDocument
from chonkie import RecursiveChunker
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import re
import pickle
import pandas as pd
import chromadb
import numpy as np
import os
import ast
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.llms import HuggingFaceHub
from dotenv import load_dotenv, find_dotenv
import bm25s
import Stemmer
from rank_bm25 import BM25Okapi
from gliner import GLiNER
from transformers import AutoTokenizer



# %%
def convert_pdf_to_docling_json():
    #docling --from pdf --to json --image-export-mode placeholder $f;
    # !for f in data/Ent_RAG/pdf_reports/*;do echo $f;filename=$(basename "$f" .pdf);json_file="drive/MyDrive/Ent_RAG/json_reports/$filename.json";if [ ! -f $json_file ]; then echo $json_file;docling --from pdf --to json --image-export-mode placeholder $f --output drive/MyDrive/Ent_RAG/json_reports --device cuda;fi;done;


# %%
def add_to_chroma_db(collection, ids, embeddings, texts):
    batch_size = 100
    for i in tqdm(range(0, len(ids), batch_size), desc="Adding to ChromaDB"):

        collection.add(
            ids=list(ids[i:i+batch_size]),
            embeddings=list(embeddings[i:i+batch_size]),
            documents=list(texts[i:i+batch_size]),
        )


# %%
def chunk_id_to_fields(chunk_id):
    return dict(tuple(part.split(":",1)) for part in chunk_id.split("$"))


# %%
def convert_docling_json_to_markdown(json_path="data/Ent_RAG/json_reports", md_path="data/Ent_RAG/md_reports"):
    Path(md_path).mkdir(parents=True, exist_ok=True)
    json_reports = sorted(Path().glob(f'{json_path}/*.json'))

    for json_report in json_reports: 
        with open(json_report) as f:
            doc = DoclingDocument.model_validate_json(f.read())
            md = doc.export_to_markdown(page_break_placeholder="<!-- page break -->")
            md_path = str(json_report.with_suffix('.md')).replace('json_reports', 'md_reports')
            with open(md_path, 'w') as g:
                g.write(md)


# %%
def chunk_and_embed_md(embedding_model, md_path="data/Ent_RAG/md_reports", chunk_info_path="data/Ent_RAG/chunk_infos.pkl"):
    def remove_html_comments(md_text):
        return re.sub(r"<!--.*?-->", "", md_text, flags=re.DOTALL)
    def remove_consecutive_whitespace(md_text):
        text = re.sub(r"([ \t])\1+", r"\1", md_text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text
    def clean_md(md_text):
        cleaned_md = md_text.replace('<!-- image -->', '')
        cleaned_md = remove_consecutive_whitespace(cleaned_md)
        return cleaned_md

    chunker = RecursiveChunker.from_recipe("markdown", lang="en")
    chunk_infos = []
    md_reports = sorted(Path().glob(f'{md_path}/*.md'))

    with tqdm(desc="Creating embeddings...") as pbar:
        for report_idx, md_report in enumerate(md_reports):
            md = Path(md_report).read_text()
            md = clean_md(md)
            md_pages = md.split("<!-- page break -->")
            for page_idx, md_page in enumerate(md_pages):
                chunks = chunker.chunk(md_page)
                for chunk_idx,chunk in enumerate(chunks):
                    embedding = embedding_model.encode(chunk.text)
                    info = {"page_idx": page_idx, "chunk_idx": chunk_idx, "doc_id": md_report.stem, "embedding": embedding} 
                    info.update(chunk.to_dict())
                    chunk_infos.append(info)               
                    pbar.update(1)
    with open("data/Ent_RAG/chunk_infos.pkl", "w+b") as f:
        pickle.dump(chunk_infos, f, protocol=4)

    return chunk_infos


# %%
def get_chunk_ner(texts, ner_model):
    def chunk_text(text, max_tokens=384):
        tokens = tokenizer.tokenize(text)
        return [
            tokenizer.convert_tokens_to_string(tokens[i:i+max_tokens])
            for i in range(0, len(tokens), max_tokens)
        ]
    
    tokenizer = model.data_processor.transformer_tokenizer
    labels = ["person", "designation", "date", "organisation", "location", "regulation", "amount", "number", "metric", "ratio", "terms", "finance", "balance sheet"]
    metadata = []
    for i,text in tqdm(enumerate(texts)):
        text = text.strip()
        if not text:
            metadata.append([])
            continue
        chunks = chunk_text(text, max_tokens=384)
        
        metadata.append(list(set([entity["text"] for batch_entities in ner_model.batch_predict_entities(chunks, labels) for entity in batch_entities])))
    return metadata




# %%
def get_bm25_fast_retriever(corpus):
    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=stemmer)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    return retriever


# %%
def get_bm25okapi_retriever(corpus):
    tokenized_corpus = [doc.split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25


# %%
if __name__ == "__main__":
    load_dotenv(find_dotenv())
    with open("data/Ent_RAG/chunk_infos.pkl", "r+b") as f:
        chunk_infos = pickle.load(f)
    with open("data/Ent_RAG/chunk_ner.pkl", "r+b") as f:
        chunk_ners = pickle.load(f)
    client = chromadb.PersistentClient(path="./chroma_data")  # persistent storage
    collection = client.get_or_create_collection(name="ent_rag_chunks")
    info_list = [(f"doc_id:{chunk_info['doc_id']}$page_idx:{chunk_info['page_idx']}$chunk_idx:{chunk_info['chunk_idx']}", chunk_info["embedding"].tolist(), chunk_info["text"]) for chunk_info in chunk_infos]
    ids, embeddings, texts = list(zip(*info_list))
    df_reports = pd.read_csv("data/Ent_RAG/subset.csv")
    sha_lookup = dict(zip(df_reports.sha1, df_reports.company_name))
    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    ner_model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
    df_ans = pd.read_json("data/Ent_RAG/answers.json")
    stemmer = Stemmer.Stemmer("english")

# %%
full_text_bm25s_retriever = get_bm25_fast_retriever(texts)



# %%
full_text_bm25okapi_retriever = get_bm25okapi_retriever(texts)

# %%
ners = [" ".join(chunk_ner) for chunk_ner in chunk_ners]
ner_bm25s_retriever = get_bm25_fast_retriever(ners)


# %%
def get_preds_vector_db(df_ans, collection, embedding_model, top_k=20):
    ref_preds = []
    for i in tqdm(range(0,len(df_ans.T))):
        qs = df_ans.T.iloc[i:i+1].index.values.tolist()
        q_embs = embedding_model.encode(qs)
        preds = collection.query(
            query_embeddings=q_embs.tolist(),
            n_results=top_k,
        )
        ref_preds.append(["{doc_id}:{page_idx}".format(**chunk_id_to_fields(item)) for item in preds["ids"][0]])
    return ref_preds



# %%
def get_preds_bm25s(df_ans, stemmer, retriever, top_k=20):
    ref_preds = []
    for i in tqdm(range(0,len(df_ans.T))):
        qs = df_ans.T.iloc[i:i+1].index.values.tolist()
        query_tokens = bm25s.tokenize(qs[0], stopwords="en", stemmer=stemmer)
        results, scores = retriever.retrieve(query_tokens, k=top_k)
        ref_preds.append(["{doc_id}:{page_idx}".format(**chunk_id_to_fields(ids[residx])) for residx in results[0]])
        
    return ref_preds



# %%
def get_preds_bm25okapi(df_ans, retriever, top_k=20):
    ref_preds = []
    for i in tqdm(range(0,len(df_ans.T))):
        qs = df_ans.T.iloc[i:i+1].index.values.tolist()
        query_tokens = qs[0].split()
        scores = retriever.get_scores(query_tokens)
        results = [np.argsort(scores)[::-1][:top_k]]
        ref_preds.append(["{doc_id}:{page_idx}".format(**chunk_id_to_fields(ids[residx])) for residx in results[0]])
        
    return ref_preds


# %%
def get_accuracy(df_ans, ref_preds):
    acc_list = []
    for i in tqdm(range(0,len(df_ans.T))):
        ref_gt = [gt for ref_pool in df_ans.T.iloc[i:i+1]["reference_pools"].values.tolist()[0] for gt in (ref_pool if isinstance(ref_pool, list) else [ref_pool])]
        if ref_gt:
            acc_list.append(len(set(ref_gt) & set(ref_preds[i])) / len(set(ref_gt)))
        else:
            acc_list.append(0 if ref_preds[i] else 1)
    #sum(acc_bm25_ner_list)/len(acc_bm25_ner_list), 
    acc  = sum(acc_list)/len(acc_list)
    return acc


# %%
ref_preds_vector_db = get_preds_vector_db(df_ans, collection, embedding_model)
get_accuracy(df_ans, ref_preds_vector_db)


# %%
ref_preds_bm25s = get_preds_bm25s(df_ans, stemmer, full_text_bm25s_retriever)
get_accuracy(df_ans, ref_preds_bm25s)

# %%
ref_preds_bm25okapi = get_preds_bm25okapi(df_ans, full_text_bm25okapi_retriever)
get_accuracy(df_ans, ref_preds_bm25okapi)

# %%
# ---- 1. Frequent terms (by term frequency) ----
tf = Counter(word for doc in tokenized_corpus for word in doc)
top_tf = tf.most_common(50)
print("Most frequent terms (TF):", top_tf)

# ---- 2. Most distinctive terms (by IDF) ----
idf_values = dict(zip(bm25.idf.keys(), bm25.idf.values()))
# Sort descending by IDF
top_idf = sorted(idf_values.items(), key=lambda x: x[1], reverse=True)[:50]
print("Most distinctive terms (IDF):", top_idf)

# ---- 3. Combined TF-IDF importance ----
tfidf_scores = {term: tf[term] * idf_values[term] for term in tf}
top_tfidf = sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True)[:50]
print("Top terms by TF-IDF:", top_tfidf)

# %%
sorted([(term,idf_values[term]) for term in text.split()], key=lambda x: x[1], reverse=True)

# %%
sorted([(term,idf_values[term]) for term in text.split()], key=lambda x: x[1], reverse=True)

# %%
tf = Counter(word for doc in tokenized_corpus[:200] for word in doc)
top_tf = tf.most_common(50)
print("Most frequent terms (TF):", top_tf)

# %%
tfidf_scores = {term: np.exp(-tf[term]) * idf_values[term] for term in tf}
top_tfidf = sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True)[:50]
print("Top terms by TF-IDF:", top_tfidf)
