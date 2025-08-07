# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     custom_cell_magics: kql
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.11.2
# ---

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

# %%
Path("data/Ent_RAG/md_reports").mkdir(parents=True, exist_ok=True)
json_reports = sorted(Path().glob('data/Ent_RAG/json_reports/*.json'))

for json_report in json_reports: 
    with open(json_report) as f:
        doc = DoclingDocument.model_validate_json(f.read())
        md = doc.export_to_markdown(page_break_placeholder="<!-- page break -->")
        md_path = str(json_report.with_suffix('.md')).replace('json_reports', 'md_reports')
        with open(md_path, 'w') as g:
            g.write(md)

# %%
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

# %%
chunker = RecursiveChunker.from_recipe("markdown", lang="en")
chunk_infos = []
md_reports = sorted(Path().glob('data/Ent_RAG/md_reports/*.md'))
parent_chunk_id = 0
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

with tqdm(desc="Creating embeddings...") as pbar:
    for report_idx, md_report in enumerate(md_reports):
        md = Path(md_report).read_text()
        md = clean_md(md)
        md_pages = md.split("<!-- page break -->")
        for page_idx, md_page in enumerate(md_pages):
            chunks = chunker.chunk(md_page)
            for chunk_idx,chunk in enumerate(chunks):
                embedding = model.encode(chunk.text)
                info = {"page_idx": page_idx, "chunk_idx": chunk_idx, "doc_id": md_report.stem, "embedding": embedding} 
                info.update(chunk.to_dict())
                chunk_infos.append(info)               
            pbar.update(1)
            if page_idx >= 5:
                    break 
                
        if report_idx >= 1:
            break


# %%
with open("data/Ent_RAG/chunk_infos.pkl", "w+b") as f:
    pickle.dump(chunk_infos, f, protocol=4)


