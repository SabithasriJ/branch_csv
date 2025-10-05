# app/core.py
import os
import io
import time
import logging
from typing import List, Tuple, Dict, Any, Optional, Iterator, Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Try optional heavy dependencies gracefully
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENT_TRANS = True
except Exception:
    HAS_SENT_TRANS = False

try:
    import chromadb
    HAS_CHROMA = True
except Exception:
    HAS_CHROMA = False

try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    HAS_RECURSIVE = True
except Exception:
    HAS_RECURSIVE = False

try:
    from sklearn.cluster import KMeans
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

try:
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_COSINE = True
except Exception:
    HAS_COSINE = False

# ------------------- Configuration -------------------
@dataclass
class BatchConfig:
    """Configuration for batch processing"""
    batch_size: int = 1000  # rows per batch
    chunk_batch_size: int = 100  # chunks to embed at once
    max_memory_mb: int = 500  # max memory per batch
    encoding: str = "utf-8"
    
class ProgressCallback:
    """Simple progress callback for tracking operations"""
    def __init__(self):
        self.current = 0
        self.total = 0
        self.stage = ""
        
    def update(self, stage: str, current: int, total: int):
        self.stage = stage
        self.current = current
        self.total = total
        pct = (current / total * 100) if total > 0 else 0
        logger.info(f"Progress [{stage}]: {current}/{total} ({pct:.1f}%)")

# ------------------- Batch CSV Loading -------------------
def estimate_csv_rows(data: bytes, sample_size: int = 10000) -> int:
    """Estimate total rows in CSV by sampling"""
    try:
        sample = data[:sample_size].decode('utf-8', errors='ignore')
        lines = sample.count('\n')
        if lines == 0:
            return 1
        total_size = len(data)
        estimated_rows = int((total_size / sample_size) * lines)
        return max(1, estimated_rows)
    except Exception:
        return 1000  # default estimate

def load_csv_in_batches(
    data: bytes, 
    batch_size: int = 1000,
    encoding: str = "utf-8",
    callback: Optional[ProgressCallback] = None
) -> Iterator[pd.DataFrame]:
    """
    Load CSV data in batches to handle large files efficiently.
    Yields dataframe batches.
    """
    b = io.BytesIO(data)
    
    # Estimate total rows for progress tracking
    estimated_rows = estimate_csv_rows(data)
    if callback:
        callback.update("loading_csv", 0, estimated_rows)
    
    row_count = 0
    try:
        # Read in chunks
        for chunk_df in pd.read_csv(b, chunksize=batch_size, encoding=encoding, 
                                     on_bad_lines='skip', low_memory=False):
            row_count += len(chunk_df)
            if callback:
                callback.update("loading_csv", row_count, estimated_rows)
            yield chunk_df
    except Exception as e:
        # Fallback: try loading entire file at once
        logger.warning(f"Batch loading failed, attempting full load: {e}")
        b.seek(0)
        try:
            df = pd.read_csv(b, encoding=encoding, on_bad_lines='skip')
            if callback:
                callback.update("loading_csv", len(df), len(df))
            yield df
        except Exception as e2:
            # Last resort: try with error handling
            b.seek(0)
            text = b.read().decode(encoding, errors="replace")
            from io import StringIO
            df = pd.read_csv(StringIO(text), on_bad_lines='skip')
            if callback:
                callback.update("loading_csv", len(df), len(df))
            yield df

def load_csv_bytes(data: bytes, encoding: str = "utf-8") -> Tuple[pd.DataFrame, Dict[str,Any]]:
    """
    Load CSV data from bytes and return (df, meta).
    Original function kept for backward compatibility.
    """
    b = io.BytesIO(data)
    try:
        df = pd.read_csv(b, on_bad_lines='skip', low_memory=False)
    except Exception:
        b.seek(0)
        text = b.read().decode(encoding, errors="replace")
        from io import StringIO
        df = pd.read_csv(StringIO(text), on_bad_lines='skip')
    meta = {"rows": len(df), "cols": len(df.columns)}
    return df, meta

def load_and_process_csv_batched(
    data: bytes,
    batch_config: BatchConfig,
    preprocess_funcs: Optional[List[Callable]] = None,
    callback: Optional[ProgressCallback] = None
) -> pd.DataFrame:
    """
    Load and preprocess CSV in batches, then combine.
    Returns the fully processed dataframe.
    """
    if preprocess_funcs is None:
        preprocess_funcs = [remove_html_values_df, normalize_whitespace_and_lower]
    
    batches = []
    for batch_df in load_csv_in_batches(data, batch_config.batch_size, 
                                        batch_config.encoding, callback):
        # Apply preprocessing to each batch
        for func in preprocess_funcs:
            batch_df = func(batch_df)
        batches.append(batch_df)
    
    # Combine all batches
    if callback:
        callback.update("combining_batches", 0, len(batches))
    
    if not batches:
        return pd.DataFrame()
    
    result = pd.concat(batches, ignore_index=True)
    
    if callback:
        callback.update("combining_batches", len(batches), len(batches))
    
    return result

# ------------------- Basic helpers -------------------
def normalize_whitespace_and_lower(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    for c in df2.select_dtypes(include=["object"]).columns:
        df2[c] = df2[c].astype(str).map(lambda s: " ".join(str(s).split()).strip().lower())
    return df2

def remove_html_values_df(df: pd.DataFrame) -> pd.DataFrame:
    import re
    df2 = df.copy()
    pattern = re.compile(r"<.*?>")
    for c in df2.select_dtypes(include=["object"]).columns:
        df2[c] = df2[c].astype(str).map(lambda s: pattern.sub(" ", s))
    return df2

def convert_data_types(df: pd.DataFrame, conversion_map: Dict[str,str]) -> pd.DataFrame:
    df2 = df.copy()
    for col, dtype in conversion_map.items():
        if col not in df2.columns:
            continue
        try:
            if dtype == 'string':
                df2[col] = df2[col].astype(str)
            elif dtype == 'integer':
                df2[col] = pd.to_numeric(df2[col], errors='coerce').fillna(0).astype(int)
            elif dtype == 'float':
                df2[col] = pd.to_numeric(df2[col], errors='coerce').astype(float)
            elif dtype == 'datetime':
                df2[col] = pd.to_datetime(df2[col], errors='coerce')
            elif dtype == 'boolean':
                df2[col] = df2[col].astype(bool)
        except Exception as e:
            logger.warning("Could not convert column %s to %s: %s", col, dtype, e)
    return df2

# ------------------- Chunking functions -------------------
def recursive_keyvalue_chunk_auto(df: pd.DataFrame) -> List[str]:
    sentences = []
    for _, row in df.iterrows():
        kv_pairs = [f"{col}: {str(val)}" for col, val in row.items() if pd.notna(val)]
        sentences.append(" | ".join(kv_pairs))
    big_text = "\n".join(sentences)
    n_rows, n_cols = df.shape

    if n_rows < 300:
        chunk_size, overlap = 400, 50
    elif n_rows < 1000:
        chunk_size, overlap = 800, 100
    else:
        chunk_size, overlap = 1200, 200

    if HAS_RECURSIVE:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", " | ", ".", " ", ""]
        )
        return splitter.split_text(big_text)
    else:
        step = max(1, chunk_size - overlap)
        return [big_text[i:i+chunk_size] for i in range(0, len(big_text), step)]

def document_based_chunking(
    df: pd.DataFrame, 
    key_column: str, 
    token_limit: int = 2000, 
    preserve_headers: bool = True
) -> Tuple[List[str], List[dict]]:
    if key_column not in df.columns:
        raise ValueError(f"Key column '{key_column}' not found")
    chunks = []
    metas = []
    grouped = df.groupby(key_column)
    chunk_index = 0
    for key_value, group in grouped:
        if preserve_headers:
            headers = ", ".join(group.columns.astype(str))
            rows_text = []
            for _, row in group.iterrows():
                row_text = ", ".join([str(val) if pd.notna(val) else "" for val in row])
                rows_text.append(row_text)
            group_text = headers + "\n" + "\n".join(rows_text)
        else:
            rows_text = []
            for _, row in group.iterrows():
                row_text = ", ".join([str(val) if pd.notna(val) else "" for val in row])
                rows_text.append(row_text)
            group_text = "\n".join(rows_text)

        token_count = len(group_text) // 4
        if token_count <= token_limit:
            chunks.append(group_text)
            metas.append({
                'chunk_index': chunk_index,
                'key_column': key_column,
                'key_value': str(key_value),
                'chunking_method': 'document_based',
                'token_count': token_count,
                'token_limit': token_limit,
                'group_size': len(group),
                'is_subchunk': False
            })
            chunk_index += 1
        else:
            num_chunks = (token_count // token_limit) + 1
            chunk_size_rows = max(1, len(group) // num_chunks)
            for i in range(num_chunks):
                start_idx = i * chunk_size_rows
                end_idx = (i + 1) * chunk_size_rows if i < num_chunks - 1 else len(group)
                if start_idx >= len(group):
                    break
                sub_group = group.iloc[start_idx:end_idx]
                if preserve_headers:
                    headers = ", ".join(sub_group.columns.astype(str))
                    rows_text = []
                    for _, row in sub_group.iterrows():
                        row_text = ", ".join([str(val) if pd.notna(val) else "" for val in row])
                        rows_text.append(row_text)
                    sub_text = headers + "\n" + "\n".join(rows_text)
                else:
                    rows_text = []
                    for _, row in sub_group.iterrows():
                        row_text = ", ".join([str(val) if pd.notna(val) else "" for val in row])
                        rows_text.append(row_text)
                    sub_text = "\n".join(rows_text)
                sub_token_count = len(sub_text) // 4
                chunks.append(sub_text)
                metas.append({
                    'chunk_index': chunk_index,
                    'key_column': key_column,
                    'key_value': str(key_value),
                    'chunking_method': 'document_based',
                    'token_count': sub_token_count,
                    'token_limit': token_limit,
                    'group_size': len(group),
                    'subchunk_index': i + 1,
                    'total_subchunks': num_chunks,
                    'is_subchunk': True
                })
                chunk_index += 1
    return chunks, metas

def row_to_full_text(row: pd.Series) -> str:
    return "|".join([f"{col}:{row[col]}" for col in row.index])

def semantic_clustering_chunking(
    df: pd.DataFrame, 
    n_clusters: Optional[int] = None, 
    chunk_size: int = 400, 
    overlap: int = 50,
    callback: Optional[ProgressCallback] = None
) -> Tuple[List[str], List[dict]]:
    texts = df.apply(row_to_full_text, axis=1).tolist()
    if len(texts) == 0:
        return [], []
    
    if callback:
        callback.update("embedding_for_clustering", 0, len(texts))
    
    # embeddings
    if HAS_SENT_TRANS:
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(texts, convert_to_tensor=False, show_progress_bar=False)
    else:
        rng = np.random.RandomState(1234)
        dim = 256
        embeddings = rng.rand(len(texts), dim)
    
    if callback:
        callback.update("embedding_for_clustering", len(texts), len(texts))
    
    if n_clusters is None:
        n_clusters = max(1, min(20, int(len(texts) / 50) + 1))
    
    if callback:
        callback.update("clustering", 0, 1)
    
    if HAS_SKLEARN:
        kmeans = KMeans(n_clusters=min(n_clusters, len(texts)), random_state=42)
        cluster_labels = kmeans.fit_predict(embeddings)
    else:
        cluster_labels = np.zeros(len(texts), dtype=int)
    
    if callback:
        callback.update("clustering", 1, 1)
    
    clusters = {}
    for i, cid in enumerate(cluster_labels):
        clusters.setdefault(int(cid), []).append(texts[i])
    
    all_chunks = []
    all_metas = []
    
    if callback:
        callback.update("creating_chunks", 0, len(clusters))
    
    for idx, (cid, cluster_texts) in enumerate(clusters.items()):
        cluster_content = "\n".join(cluster_texts)
        if HAS_RECURSIVE:
            splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
            chunks = splitter.split_text(cluster_content)
        else:
            step = max(1, chunk_size - overlap)
            chunks = [cluster_content[i:i+chunk_size] for i in range(0, len(cluster_content), step)]
        for chunk_idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metas.append({
                "cluster": int(cid),
                "cluster_size": len(cluster_texts),
                "chunk_index": chunk_idx,
                "total_chunks_in_cluster": len(chunks)
            })
        if callback:
            callback.update("creating_chunks", idx + 1, len(clusters))
    
    return all_chunks, all_metas

def fixed_row_batching(df: pd.DataFrame, rows_per_batch: int = 50) -> Tuple[List[str], List[dict]]:
    rows_text = df.astype(str).apply(lambda r: " | ".join([f"{c}:{r[c]}" for c in df.columns]), axis=1).tolist()
    chunks, metas = [], []
    for i in range(0, len(rows_text), rows_per_batch):
        batch = "\n".join(rows_text[i:i+rows_per_batch])
        chunks.append(batch)
        metas.append({"rows_in_batch": min(rows_per_batch, max(0, len(rows_text)-i)), "batch_index": i//rows_per_batch})
    return chunks, metas

# ------------------- Batched Embedding helpers -------------------
def embed_texts_batched(
    chunks: List[str], 
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 100,
    callback: Optional[ProgressCallback] = None
) -> Tuple[Optional[SentenceTransformer], np.ndarray]:
    """
    Embed texts in batches to handle large chunk lists efficiently.
    """
    if len(chunks) == 0:
        return None, np.zeros((0, 0), dtype=np.float32)
    
    if callback:
        callback.update("embedding", 0, len(chunks))
    
    if HAS_SENT_TRANS:
        model = SentenceTransformer(model_name)
        all_embeddings = []
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            batch_embs = model.encode(batch, show_progress_bar=False)
            all_embeddings.append(np.asarray(batch_embs, dtype=np.float32))
            
            if callback:
                callback.update("embedding", min(i + batch_size, len(chunks)), len(chunks))
        
        arr = np.vstack(all_embeddings) if all_embeddings else np.zeros((0, 0), dtype=np.float32)
        return model, arr
    else:
        # Fallback to random embeddings
        rng = np.random.RandomState(1234)
        dim = 256
        arr = rng.rand(len(chunks), dim).astype(np.float32)
        
        if callback:
            callback.update("embedding", len(chunks), len(chunks))
        
        return None, arr

def embed_texts(chunks: List[str], model_name: str = "all-MiniLM-L6-v2") -> Tuple[Optional[SentenceTransformer], np.ndarray]:
    """
    Original embed function kept for backward compatibility.
    """
    return embed_texts_batched(chunks, model_name, batch_size=100, callback=None)

def ensure_python_floats(emb_arr: np.ndarray) -> List[List[float]]:
    if emb_arr is None:
        return []
    if isinstance(emb_arr, np.ndarray):
        return emb_arr.astype(float).tolist()
    return [[float(x) for x in vec] for vec in emb_arr]

# ------------------- Simple in-memory store helpers -------------------
class SimpleMemoryStore:
    def __init__(self):
        self.chunks: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.metadatas: List[dict] = []

    def add(self, chunks: List[str], embeddings: np.ndarray, metadatas: Optional[List[dict]] = None):
        start = len(self.chunks)
        self.chunks.extend(chunks)
        if self.embeddings is None:
            self.embeddings = np.copy(embeddings)
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings])
        if metadatas:
            self.metadatas.extend(metadatas)
        else:
            self.metadatas.extend([{} for _ in chunks])
        return {"stored": True, "type": "memory", "n_vectors": len(self.chunks), "start_index": start}

    def query(self, query_embedding: np.ndarray, k=5):
        if self.embeddings is None or self.embeddings.shape[0]==0:
            return [], [], []
        q = query_embedding.reshape(1, -1)
        if HAS_COSINE:
            sims = cosine_similarity(q, self.embeddings)[0]
            idxs = np.argsort(-sims)[:k]
            docs = [self.chunks[i] for i in idxs]
            dists = (1 - sims[idxs]).tolist()
            metas = [self.metadatas[i] if i < len(self.metadatas) else None for i in idxs]
            return docs, dists, metas
        else:
            sims = (self.embeddings @ q.T).reshape(-1)
            idxs = np.argsort(-sims)[:k]
            docs = [self.chunks[i] for i in idxs]
            dists = [float(sims[i]) for i in idxs]
            metas = [self.metadatas[i] if i < len(self.metadatas) else None for i in idxs]
            return docs, dists, metas
    
    def clear(self):
        """Clear all stored data"""
        self.chunks = []
        self.embeddings = None
        self.metadatas = []

# Export things
__all__ = [
    "BatchConfig",
    "ProgressCallback",
    "load_csv_bytes",
    "load_csv_in_batches",
    "load_and_process_csv_batched",
    "normalize_whitespace_and_lower",
    "remove_html_values_df",
    "convert_data_types",
    "recursive_keyvalue_chunk_auto",
    "document_based_chunking",
    "semantic_clustering_chunking",
    "fixed_row_batching",
    "embed_texts",
    "embed_texts_batched",
    "ensure_python_floats",
    "SimpleMemoryStore",
]



# # app/core.py
# import os
# import io
# import time
# import logging
# from typing import List, Tuple, Dict, Any, Optional

# import numpy as np
# import pandas as pd

# logger = logging.getLogger(__name__)

# # Try optional heavy dependencies gracefully
# try:
#     from sentence_transformers import SentenceTransformer
#     HAS_SENT_TRANS = True
# except Exception:
#     HAS_SENT_TRANS = False

# try:
#     import chromadb
#     HAS_CHROMA = True
# except Exception:
#     HAS_CHROMA = False

# try:
#     import faiss
#     HAS_FAISS = True
# except Exception:
#     HAS_FAISS = False

# try:
#     from langchain.text_splitter import RecursiveCharacterTextSplitter
#     HAS_RECURSIVE = True
# except Exception:
#     HAS_RECURSIVE = False

# try:
#     from sklearn.cluster import KMeans
#     HAS_SKLEARN = True
# except Exception:
#     HAS_SKLEARN = False

# try:
#     from sklearn.metrics.pairwise import cosine_similarity
#     HAS_COSINE = True
# except Exception:
#     HAS_COSINE = False

# # ------------------- Basic helpers -------------------
# def load_csv_bytes(data: bytes, encoding: str = "utf-8") -> Tuple[pd.DataFrame, Dict[str,Any]]:
#     """
#     Load CSV data from bytes and return (df, meta).
#     """
#     b = io.BytesIO(data)
#     try:
#         df = pd.read_csv(b)
#     except Exception:
#         b.seek(0)
#         text = b.read().decode(encoding, errors="replace")
#         from io import StringIO
#         df = pd.read_csv(StringIO(text))
#     meta = {"rows": len(df), "cols": len(df.columns)}
#     return df, meta

# def normalize_whitespace_and_lower(df: pd.DataFrame) -> pd.DataFrame:
#     df2 = df.copy()
#     for c in df2.select_dtypes(include=["object"]).columns:
#         df2[c] = df2[c].astype(str).map(lambda s: " ".join(str(s).split()).strip().lower())
#     return df2

# def remove_html_values_df(df: pd.DataFrame) -> pd.DataFrame:
#     import re
#     df2 = df.copy()
#     pattern = re.compile(r"<.*?>")
#     for c in df2.select_dtypes(include=["object"]).columns:
#         df2[c] = df2[c].astype(str).map(lambda s: pattern.sub(" ", s))
#     return df2

# def convert_data_types(df: pd.DataFrame, conversion_map: Dict[str,str]) -> pd.DataFrame:
#     df2 = df.copy()
#     for col, dtype in conversion_map.items():
#         if col not in df2.columns:
#             continue
#         try:
#             if dtype == 'string':
#                 df2[col] = df2[col].astype(str)
#             elif dtype == 'integer':
#                 df2[col] = pd.to_numeric(df2[col], errors='coerce').fillna(0).astype(int)
#             elif dtype == 'float':
#                 df2[col] = pd.to_numeric(df2[col], errors='coerce').astype(float)
#             elif dtype == 'datetime':
#                 df2[col] = pd.to_datetime(df2[col], errors='coerce')
#             elif dtype == 'boolean':
#                 df2[col] = df2[col].astype(bool)
#         except Exception as e:
#             logger.warning("Could not convert column %s to %s: %s", col, dtype, e)
#     return df2

# # ------------------- Chunking functions -------------------
# def recursive_keyvalue_chunk_auto(df: pd.DataFrame) -> List[str]:
#     sentences = []
#     for _, row in df.iterrows():
#         kv_pairs = [f"{col}: {str(val)}" for col, val in row.items() if pd.notna(val)]
#         sentences.append(" | ".join(kv_pairs))
#     big_text = "\n".join(sentences)
#     n_rows, n_cols = df.shape

#     if n_rows < 300:
#         chunk_size, overlap = 400, 50
#     elif n_rows < 1000:
#         chunk_size, overlap = 800, 100
#     else:
#         chunk_size, overlap = 1200, 200

#     if HAS_RECURSIVE:
#         splitter = RecursiveCharacterTextSplitter(
#             chunk_size=chunk_size,
#             chunk_overlap=overlap,
#             separators=["\n\n", "\n", " | ", ".", " ", ""]
#         )
#         return splitter.split_text(big_text)
#     else:
#         step = max(1, chunk_size - overlap)
#         return [big_text[i:i+chunk_size] for i in range(0, len(big_text), step)]

# def document_based_chunking(df: pd.DataFrame, key_column: str, token_limit: int = 2000, preserve_headers: bool = True) -> Tuple[List[str], List[dict]]:
#     if key_column not in df.columns:
#         raise ValueError(f"Key column '{key_column}' not found")
#     chunks = []
#     metas = []
#     grouped = df.groupby(key_column)
#     chunk_index = 0
#     for key_value, group in grouped:
#         if preserve_headers:
#             headers = ", ".join(group.columns.astype(str))
#             rows_text = []
#             for _, row in group.iterrows():
#                 row_text = ", ".join([str(val) if pd.notna(val) else "" for val in row])
#                 rows_text.append(row_text)
#             group_text = headers + "\n" + "\n".join(rows_text)
#         else:
#             rows_text = []
#             for _, row in group.iterrows():
#                 row_text = ", ".join([str(val) if pd.notna(val) else "" for val in row])
#                 rows_text.append(row_text)
#             group_text = "\n".join(rows_text)

#         token_count = len(group_text) // 4
#         if token_count <= token_limit:
#             chunks.append(group_text)
#             metas.append({
#                 'chunk_index': chunk_index,
#                 'key_column': key_column,
#                 'key_value': str(key_value),
#                 'chunking_method': 'document_based',
#                 'token_count': token_count,
#                 'token_limit': token_limit,
#                 'group_size': len(group),
#                 'is_subchunk': False
#             })
#             chunk_index += 1
#         else:
#             num_chunks = (token_count // token_limit) + 1
#             chunk_size_rows = max(1, len(group) // num_chunks)
#             for i in range(num_chunks):
#                 start_idx = i * chunk_size_rows
#                 end_idx = (i + 1) * chunk_size_rows if i < num_chunks - 1 else len(group)
#                 if start_idx >= len(group):
#                     break
#                 sub_group = group.iloc[start_idx:end_idx]
#                 if preserve_headers:
#                     headers = ", ".join(sub_group.columns.astype(str))
#                     rows_text = []
#                     for _, row in sub_group.iterrows():
#                         row_text = ", ".join([str(val) if pd.notna(val) else "" for val in row])
#                         rows_text.append(row_text)
#                     sub_text = headers + "\n" + "\n".join(rows_text)
#                 else:
#                     rows_text = []
#                     for _, row in sub_group.iterrows():
#                         row_text = ", ".join([str(val) if pd.notna(val) else "" for val in row])
#                         rows_text.append(row_text)
#                     sub_text = "\n".join(rows_text)
#                 sub_token_count = len(sub_text) // 4
#                 chunks.append(sub_text)
#                 metas.append({
#                     'chunk_index': chunk_index,
#                     'key_column': key_column,
#                     'key_value': str(key_value),
#                     'chunking_method': 'document_based',
#                     'token_count': sub_token_count,
#                     'token_limit': token_limit,
#                     'group_size': len(group),
#                     'subchunk_index': i + 1,
#                     'total_subchunks': num_chunks,
#                     'is_subchunk': True
#                 })
#                 chunk_index += 1
#     return chunks, metas

# def row_to_full_text(row: pd.Series) -> str:
#     return "|".join([f"{col}:{row[col]}" for col in row.index])

# def semantic_clustering_chunking(df: pd.DataFrame, n_clusters: Optional[int] = None, chunk_size: int = 400, overlap: int = 50) -> Tuple[List[str], List[dict]]:
#     texts = df.apply(row_to_full_text, axis=1).tolist()
#     if len(texts) == 0:
#         return [], []
#     # embeddings
#     if HAS_SENT_TRANS:
#         model = SentenceTransformer("all-MiniLM-L6-v2")
#         embeddings = model.encode(texts, convert_to_tensor=False)
#     else:
#         rng = np.random.RandomState(1234)
#         dim = 256
#         embeddings = rng.rand(len(texts), dim)
#     if n_clusters is None:
#         n_clusters = max(1, min(20, int(len(texts) / 50) + 1))
#     if HAS_SKLEARN:
#         kmeans = KMeans(n_clusters=min(n_clusters, len(texts)), random_state=42)
#         cluster_labels = kmeans.fit_predict(embeddings)
#     else:
#         cluster_labels = np.zeros(len(texts), dtype=int)
#     clusters = {}
#     for i, cid in enumerate(cluster_labels):
#         clusters.setdefault(int(cid), []).append(texts[i])
#     all_chunks = []
#     all_metas = []
#     for cid, cluster_texts in clusters.items():
#         cluster_content = "\n".join(cluster_texts)
#         if HAS_RECURSIVE:
#             splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
#             chunks = splitter.split_text(cluster_content)
#         else:
#             step = max(1, chunk_size - overlap)
#             chunks = [cluster_content[i:i+chunk_size] for i in range(0, len(cluster_content), step)]
#         for chunk_idx, chunk in enumerate(chunks):
#             all_chunks.append(chunk)
#             all_metas.append({
#                 "cluster": int(cid),
#                 "cluster_size": len(cluster_texts),
#                 "chunk_index": chunk_idx,
#                 "total_chunks_in_cluster": len(chunks)
#             })
#     return all_chunks, all_metas

# def fixed_row_batching(df: pd.DataFrame, rows_per_batch: int = 50) -> Tuple[List[str], List[dict]]:
#     rows_text = df.astype(str).apply(lambda r: " | ".join([f"{c}:{r[c]}" for c in df.columns]), axis=1).tolist()
#     chunks, metas = [], []
#     for i in range(0, len(rows_text), rows_per_batch):
#         batch = "\n".join(rows_text[i:i+rows_per_batch])
#         chunks.append(batch)
#         metas.append({"rows_in_batch": min(rows_per_batch, max(0, len(rows_text)-i)), "batch_index": i//rows_per_batch})
#     return chunks, metas

# # ------------------- Embedding helpers -------------------
# def embed_texts(chunks: List[str], model_name: str = "all-MiniLM-L6-v2") -> Tuple[Optional[SentenceTransformer], np.ndarray]:
#     if len(chunks) == 0:
#         return None, np.zeros((0, 0), dtype=np.float32)
#     if HAS_SENT_TRANS:
#         model = SentenceTransformer(model_name)
#         embs = model.encode(chunks, show_progress_bar=False)
#         arr = np.asarray(embs, dtype=np.float32)
#         return model, arr
#     rng = np.random.RandomState(1234)
#     dim = 256
#     arr = rng.rand(len(chunks), dim).astype(np.float32)
#     return None, arr

# def ensure_python_floats(emb_arr: np.ndarray) -> List[List[float]]:
#     if emb_arr is None:
#         return []
#     if isinstance(emb_arr, np.ndarray):
#         return emb_arr.astype(float).tolist()
#     return [[float(x) for x in vec] for vec in emb_arr]

# # ------------------- Simple in-memory store helpers -------------------
# # For a minimal, dependency-light API we'll implement an in-memory vector store and optional chroma/faiss hooks.
# class SimpleMemoryStore:
#     def __init__(self):
#         self.chunks: List[str] = []
#         self.embeddings: Optional[np.ndarray] = None
#         self.metadatas: List[dict] = []

#     def add(self, chunks: List[str], embeddings: np.ndarray, metadatas: Optional[List[dict]] = None):
#         start = len(self.chunks)
#         self.chunks.extend(chunks)
#         if self.embeddings is None:
#             self.embeddings = np.copy(embeddings)
#         else:
#             self.embeddings = np.vstack([self.embeddings, embeddings])
#         if metadatas:
#             self.metadatas.extend(metadatas)
#         else:
#             self.metadatas.extend([{} for _ in chunks])
#         return {"stored": True, "type": "memory", "n_vectors": len(self.chunks), "start_index": start}

#     def query(self, query_embedding: np.ndarray, k=5):
#         if self.embeddings is None or self.embeddings.shape[0]==0:
#             return [], [], []
#         q = query_embedding.reshape(1, -1)
#         if HAS_COSINE:
#             sims = cosine_similarity(q, self.embeddings)[0]
#             idxs = np.argsort(-sims)[:k]
#             docs = [self.chunks[i] for i in idxs]
#             dists = (1 - sims[idxs]).tolist()
#             metas = [self.metadatas[i] if i < len(self.metadatas) else None for i in idxs]
#             return docs, dists, metas
#         else:
#             sims = (self.embeddings @ q.T).reshape(-1)
#             idxs = np.argsort(-sims)[:k]
#             docs = [self.chunks[i] for i in idxs]
#             dists = [float(sims[i]) for i in idxs]
#             metas = [self.metadatas[i] if i < len(self.metadatas) else None for i in idxs]
#             return docs, dists, metas

# # Export things
# __all__ = [
#     "load_csv_bytes",
#     "normalize_whitespace_and_lower",
#     "remove_html_values_df",
#     "convert_data_types",
#     "recursive_keyvalue_chunk_auto",
#     "document_based_chunking",
#     "semantic_clustering_chunking",
#     "fixed_row_batching",
#     "embed_texts",
#     "ensure_python_floats",
#     "SimpleMemoryStore",
# ]
