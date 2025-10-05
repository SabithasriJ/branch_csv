# app/main.py
import os
import logging
import tempfile
import json
import asyncio
from typing import Optional, Dict, Any
import numpy as np

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from .core import (
    BatchConfig,
    ProgressCallback,
    load_csv_bytes,
    load_and_process_csv_batched,
    normalize_whitespace_and_lower,
    remove_html_values_df,
    convert_data_types,
    recursive_keyvalue_chunk_auto,
    document_based_chunking,
    semantic_clustering_chunking,
    fixed_row_batching,
    embed_texts_batched,
)
from .storage import GLOBAL_STORE
from .schemas import (
    ProcessResponse, 
    ChunkRequest, 
    EmbedResponse, 
    SearchRequest,
    BatchProcessRequest,
    ProcessingStatus
)

logger = logging.getLogger("uvicorn.error")

app = FastAPI(
    title="Chunking Optimizer API",
    description="High-performance CSV processing with batch support for large datasets",
    version="2.0"
)

# Add CORS middleware for web access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global metadata holder
APP_META = {
    "last_df": None,
    "last_chunks": [],
    "last_metas": [],
    "last_embeddings": None,
    "last_model": None,
    "last_store_info": None,
    "processing_status": {},  # task_id -> status dict
    "progress_callbacks": {},  # task_id -> ProgressCallback
}

# ------------------- Helper Functions -------------------
def generate_task_id() -> str:
    """Generate unique task ID"""
    import uuid
    return str(uuid.uuid4())

def get_processing_status(task_id: str) -> Dict[str, Any]:
    """Get current processing status for a task"""
    if task_id not in APP_META["processing_status"]:
        return {"status": "not_found", "task_id": task_id}
    return APP_META["processing_status"][task_id]

async def process_csv_background(
    task_id: str,
    data: bytes,
    chunk_method: str,
    chunk_params: Dict[str, Any],
    batch_config: BatchConfig
):
    """Background task for processing large CSV files"""
    try:
        APP_META["processing_status"][task_id] = {
            "status": "processing",
            "stage": "loading",
            "progress": 0,
            "total": 100
        }
        
        # Create progress callback
        callback = ProgressCallback()
        APP_META["progress_callbacks"][task_id] = callback
        
        # Load and preprocess CSV in batches
        df = load_and_process_csv_batched(
            data=data,
            batch_config=batch_config,
            callback=callback
        )
        
        APP_META["last_df"] = df
        APP_META["processing_status"][task_id]["stage"] = "chunking"
        
        # Chunk the data
        chunks, metas = await asyncio.to_thread(
            chunk_dataframe,
            df,
            chunk_method,
            chunk_params,
            callback
        )
        
        APP_META["last_chunks"] = chunks
        APP_META["last_metas"] = metas
        APP_META["processing_status"][task_id]["stage"] = "embedding"
        
        # Embed chunks in batches
        model, emb_arr = embed_texts_batched(
            chunks=chunks,
            model_name=chunk_params.get("model_name", "all-MiniLM-L6-v2"),
            batch_size=batch_config.chunk_batch_size,
            callback=callback
        )
        
        APP_META["last_model"] = model
        APP_META["last_embeddings"] = emb_arr
        APP_META["processing_status"][task_id]["stage"] = "storing"
        
        # Store in memory
        store_info = GLOBAL_STORE.add(chunks, emb_arr, metas)
        APP_META["last_store_info"] = store_info
        
        # Update final status
        APP_META["processing_status"][task_id] = {
            "status": "completed",
            "stage": "done",
            "progress": 100,
            "total": 100,
            "result": {
                "rows": len(df),
                "cols": len(df.columns),
                "chunks_count": len(chunks),
                "vectors_stored": store_info["n_vectors"]
            }
        }
        
    except Exception as e:
        logger.exception(f"Background processing failed for task {task_id}: {e}")
        APP_META["processing_status"][task_id] = {
            "status": "failed",
            "stage": "error",
            "error": str(e)
        }

def chunk_dataframe(
    df,
    method: str,
    params: Dict[str, Any],
    callback: Optional[ProgressCallback] = None
):
    """Chunk dataframe based on method"""
    if method == "semantic_cluster":
        return semantic_clustering_chunking(
            df,
            n_clusters=params.get("n_clusters"),
            chunk_size=params.get("chunk_size", 400),
            overlap=params.get("overlap", 50),
            callback=callback
        )
    elif method == "recursive_kv":
        chunks = recursive_keyvalue_chunk_auto(df)
        return chunks, [{} for _ in chunks]
    elif method == "fixed_row":
        return fixed_row_batching(
            df, 
            rows_per_batch=params.get("rows_per_batch", 50)
        )
    elif method == "document_based":
        key_col = params.get("key_column", df.columns[0])
        return document_based_chunking(
            df, 
            key_col,
            token_limit=params.get("token_limit", 2000),
            preserve_headers=params.get("preserve_headers", True)
        )
    else:
        raise ValueError(f"Unknown chunk method: {method}")

# ------------------- API Endpoints -------------------
@app.get("/")
def root():
    return {
        "message": "Chunking Optimizer API v2.0 - Batch Processing Enabled",
        "docs": "/docs",
        "features": [
            "Batch CSV processing for large datasets",
            "Multiple chunking strategies",
            "Semantic embeddings",
            "Vector storage and search",
            "Async processing with progress tracking"
        ]
    }

@app.post("/process", response_model=ProcessResponse)
async def process_csv(
    file: UploadFile = File(...),
    chunk_method: Optional[str] = Form("semantic_cluster"),
    chunk_params: Optional[str] = Form(None),  # JSON string
    batch_size: Optional[int] = Form(1000),
    use_batching: Optional[bool] = Form(False)
):
    """
    Upload CSV, preprocess, chunk, embed, and store.
    For large files, set use_batching=True for memory-efficient processing.
    """
    data = await file.read()
    
    # Parse chunk params if provided
    params = {}
    if chunk_params:
        try:
            params = json.loads(chunk_params)
        except Exception as e:
            logger.warning(f"Failed to parse chunk_params: {e}")
    
    # Configure batch processing
    batch_config = BatchConfig(batch_size=batch_size)
    
    if use_batching:
        # Use batch processing for large files
        callback = ProgressCallback()
        df = load_and_process_csv_batched(
            data=data,
            batch_config=batch_config,
            callback=callback
        )
    else:
        # Original single-pass processing
        df, meta = load_csv_bytes(data)
        df = remove_html_values_df(df)
        df = normalize_whitespace_and_lower(df)
    
    APP_META["last_df"] = df
    
    # Chunk the data
    try:
        chunks, metas = chunk_dataframe(df, chunk_method, params)
    except Exception as e:
        logger.exception("Chunking failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    
    APP_META["last_chunks"] = chunks
    APP_META["last_metas"] = metas
    
    # Embed chunks
    model_name = params.get("model_name", "all-MiniLM-L6-v2")
    if use_batching:
        model, emb_arr = embed_texts_batched(
            chunks, 
            model_name=model_name,
            batch_size=batch_config.chunk_batch_size
        )
    else:
        from .core import embed_texts
        model, emb_arr = embed_texts(chunks, model_name)
    
    APP_META["last_model"] = model
    APP_META["last_embeddings"] = emb_arr
    
    # Store in memory
    store_info = GLOBAL_STORE.add(chunks, emb_arr, metas)
    APP_META["last_store_info"] = store_info
    
    sample_chunks = chunks[:5]
    return ProcessResponse(
        status="success",
        rows=len(df),
        cols=len(df.columns),
        chunks_count=len(chunks),
        sample_chunks=sample_chunks
    )

@app.post("/process-async")
async def process_csv_async(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    chunk_method: Optional[str] = Form("semantic_cluster"),
    chunk_params: Optional[str] = Form(None),
    batch_size: Optional[int] = Form(1000)
):
    """
    Upload CSV for asynchronous processing (recommended for large files).
    Returns a task_id to check progress via /status/{task_id}
    """
    data = await file.read()
    
    # Parse chunk params
    params = {}
    if chunk_params:
        try:
            params = json.loads(chunk_params)
        except Exception as e:
            logger.warning(f"Failed to parse chunk_params: {e}")
    
    # Generate task ID
    task_id = generate_task_id()
    
    # Configure batch processing
    batch_config = BatchConfig(batch_size=batch_size)
    
    # Start background processing
    background_tasks.add_task(
        process_csv_background,
        task_id=task_id,
        data=data,
        chunk_method=chunk_method,
        chunk_params=params,
        batch_config=batch_config
    )
    
    return {
        "status": "processing",
        "task_id": task_id,
        "message": "Processing started. Check /status/{task_id} for progress"
    }

@app.get("/status/{task_id}", response_model=ProcessingStatus)
async def get_status(task_id: str):
    """
    Get processing status for an async task.
    """
    status = get_processing_status(task_id)
    
    # Add progress callback data if available
    if task_id in APP_META["progress_callbacks"]:
        callback = APP_META["progress_callbacks"][task_id]
        status["progress"] = callback.current
        status["total"] = callback.total
        status["stage"] = callback.stage
    
    return status

@app.post("/chunk")
async def chunk_only(req: ChunkRequest):
    """
    Re-chunk the last uploaded dataframe with chosen method (no re-upload).
    """
    df = APP_META.get("last_df")
    if df is None:
        raise HTTPException(
            status_code=400, 
            detail="No dataframe loaded. Upload via /process first."
        )
    
    method = req.method
    params = req.params or {}
    conversion_map = req.conversion_map or {}
    
    if conversion_map:
        df = convert_data_types(df, conversion_map)
        APP_META["last_df"] = df
    
    try:
        chunks, metas = chunk_dataframe(df, method, params)
    except Exception as e:
        logger.exception("Chunking failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    
    APP_META["last_chunks"] = chunks
    APP_META["last_metas"] = metas
    
    return {
        "status": "ok",
        "chunks": len(chunks),
        "sample": chunks[:3] if chunks else []
    }

@app.post("/embed", response_model=EmbedResponse)
async def embed_now(
    model_name: Optional[str] = Form("all-MiniLM-L6-v2"),
    use_batching: Optional[bool] = Form(True),
    batch_size: Optional[int] = Form(100)
):
    """
    Embed last chunks and store embeddings to memory store.
    """
    chunks = APP_META.get("last_chunks")
    if not chunks:
        raise HTTPException(
            status_code=400, 
            detail="No chunks available. Run /process or /chunk first."
        )
    
    if use_batching:
        model, emb_arr = embed_texts_batched(
            chunks, 
            model_name=model_name,
            batch_size=batch_size
        )
    else:
        from .core import embed_texts
        model, emb_arr = embed_texts(chunks, model_name)
    
    APP_META["last_model"] = model
    APP_META["last_embeddings"] = emb_arr
    
    store_info = GLOBAL_STORE.add(chunks, emb_arr, APP_META.get("last_metas"))
    APP_META["last_store_info"] = store_info
    
    return EmbedResponse(
        status="ok", 
        n_vectors=int(store_info["n_vectors"])
    )

@app.post("/search")
async def search(req: SearchRequest):
    """
    Search the memory store for the query.
    """
    q = req.query
    k = req.top_k
    
    if APP_META.get("last_model") is not None:
        try:
            q_emb = APP_META["last_model"].encode([q])
            q_arr = np.asarray(q_emb, dtype=np.float32)
        except Exception as e:
            logger.warning("Embedding query failed with model: %s", e)
            rng = np.random.RandomState(abs(hash(q)) % (2**32))
            dim = (APP_META["last_embeddings"].shape[1] 
                   if APP_META["last_embeddings"] is not None 
                   and APP_META["last_embeddings"].ndim == 2 
                   else 256)
            q_arr = rng.rand(1, dim).astype(np.float32)
    else:
        rng = np.random.RandomState(abs(hash(q)) % (2**32))
        dim = (APP_META["last_embeddings"].shape[1] 
               if APP_META["last_embeddings"] is not None 
               and APP_META["last_embeddings"].ndim == 2 
               else 256)
        q_arr = rng.rand(1, dim).astype(np.float32)
    
    docs, dists, metas = GLOBAL_STORE.query(q_arr, k=k)
    
    results = []
    for i, doc in enumerate(docs):
        results.append({
            "text": doc,
            "distance": float(dists[i]) if i < len(dists) else None,
            "meta": metas[i] if i < len(metas) else None,
            "rank": i + 1
        })
    
    return {
        "query": q,
        "results": results,
        "total_results": len(results)
    }

@app.get("/stats")
async def get_stats():
    """
    Get comprehensive statistics about the current state.
    """
    df = APP_META.get("last_df")
    
    stats = {
        "has_dataframe": df is not None,
        "dataframe_shape": list(df.shape) if df is not None else None,
        "n_chunks": len(APP_META["last_chunks"]),
        "n_vectors": (APP_META["last_store_info"]["n_vectors"] 
                     if APP_META["last_store_info"] else 0),
        "embedding_dim": (APP_META["last_embeddings"].shape[1] 
                         if APP_META["last_embeddings"] is not None 
                         and APP_META["last_embeddings"].ndim == 2 
                         else None),
        "has_model": APP_META.get("last_model") is not None,
        "active_tasks": len([t for t, s in APP_META["processing_status"].items() 
                            if s.get("status") == "processing"])
    }
    
    return stats

@app.post("/clear")
async def clear_data():
    """
    Clear all stored data and reset the application state.
    """
    APP_META["last_df"] = None
    APP_META["last_chunks"] = []
    APP_META["last_metas"] = []
    APP_META["last_embeddings"] = None
    APP_META["last_model"] = None
    APP_META["last_store_info"] = None
    
    GLOBAL_STORE.clear()
    
    return {
        "status": "cleared",
        "message": "All data has been cleared"
    }

@app.get("/health")
async def health_check():
    """
    Health check endpoint for monitoring.
    """
    return {
        "status": "healthy",
        "version": "2.0",
        "batch_processing": True
    }

# Legacy endpoint for backward compatibility
@app.get("/status")
async def status():
    """Legacy status endpoint (deprecated - use /stats)"""
    return await get_stats()






# # app/main.py
# import os
# import logging
# import tempfile
# import numpy as np
# from fastapi import FastAPI, File, UploadFile, Form, HTTPException
# from fastapi.responses import JSONResponse
# from typing import Optional

# from .core import (
#     load_csv_bytes,
#     normalize_whitespace_and_lower,
#     remove_html_values_df,
#     convert_data_types,
#     recursive_keyvalue_chunk_auto,
#     document_based_chunking,
#     semantic_clustering_chunking,
#     fixed_row_batching,
#     embed_texts,
# )
# from .storage import GLOBAL_STORE
# from .schemas import ProcessResponse, ChunkRequest, EmbedResponse, SearchRequest

# logger = logging.getLogger("uvicorn.error")

# app = FastAPI(title="Chunking Optimizer API")

# # A simple metadata holder for last processed file
# APP_META = {
#     "last_df": None,
#     "last_chunks": [],
#     "last_metas": [],
#     "last_embeddings": None,
#     "last_model": None,
#     "last_store_info": None,
# }

# @app.get("/")
# def root():
#     return {"message": "Chunking Optimizer API - use /docs for interactive docs"}

# @app.post("/process", response_model=ProcessResponse)
# async def process_csv(
#     file: UploadFile = File(...),
#     chunk_method: Optional[str] = Form("semantic_cluster"),
#     chunk_params: Optional[str] = Form(None)  # JSON string for params (optional)
# ):
#     """
#     Upload CSV, preprocess, chunk (using default or requested method), embed, and store (memory).
#     Returns basic info and sample chunks.
#     """
#     data = await file.read()
#     df, meta = load_csv_bytes(data)
#     # basic preprocess pipeline
#     df = remove_html_values_df(df)
#     df = normalize_whitespace_and_lower(df)
#     APP_META["last_df"] = df
#     # choose chunking method
#     try:
#         if chunk_method == "semantic_cluster":
#             chunks, metas = semantic_clustering_chunking(df)
#         elif chunk_method == "recursive_kv":
#             chunks = recursive_keyvalue_chunk_auto(df)
#             metas = [{} for _ in chunks]
#         elif chunk_method == "fixed_row":
#             # default 50 rows per batch
#             chunks, metas = fixed_row_batching(df, rows_per_batch=50)
#         elif chunk_method == "document_based":
#             # require a key column fallback to first column
#             key_col = df.columns[0]
#             chunks, metas = document_based_chunking(df, key_col)
#         else:
#             raise HTTPException(status_code=400, detail="unknown chunk_method")
#     except Exception as e:
#         logger.exception("Chunking failed: %s", e)
#         raise HTTPException(status_code=500, detail=str(e))
#     APP_META["last_chunks"] = chunks
#     APP_META["last_metas"] = metas

#     # embeddings
#     model, emb_arr = embed_texts(chunks)
#     APP_META["last_model"] = model
#     APP_META["last_embeddings"] = emb_arr

#     # store in memory
#     store_info = GLOBAL_STORE.add(chunks, emb_arr, metas)
#     APP_META["last_store_info"] = store_info

#     sample_chunks = chunks[:5]
#     return ProcessResponse(
#         status="success",
#         rows=int(meta["rows"]),
#         cols=int(meta["cols"]),
#         chunks_count=len(chunks),
#         sample_chunks=sample_chunks
#     )

# @app.post("/chunk")
# async def chunk_only(req: ChunkRequest):
#     """
#     Re-chunk the last uploaded dataframe with chosen method (no re-upload).
#     """
#     df = APP_META.get("last_df")
#     if df is None:
#         raise HTTPException(status_code=400, detail="No dataframe loaded. Upload via /process first.")
#     method = req.method
#     params = req.params or {}
#     conversion_map = req.conversion_map or {}
#     if conversion_map:
#         df = convert_data_types(df, conversion_map)
#         APP_META["last_df"] = df
#     if method == "semantic_cluster":
#         chunks, metas = semantic_clustering_chunking(df,
#                                                      n_clusters=params.get("n_clusters"),
#                                                      chunk_size=params.get("chunk_size", 400),
#                                                      overlap=params.get("overlap", 50))
#     elif method == "recursive_kv":
#         chunks = recursive_keyvalue_chunk_auto(df)
#         metas = [{} for _ in chunks]
#     elif method == "fixed_row":
#         chunks, metas = fixed_row_batching(df, rows_per_batch=params.get("rows_per_batch", 50))
#     elif method == "document_based":
#         key_col = params.get("key_column", df.columns[0])
#         chunks, metas = document_based_chunking(df, key_col, token_limit=params.get("token_limit", 2000), preserve_headers=params.get("preserve_headers", True))
#     else:
#         raise HTTPException(status_code=400, detail="unsupported chunk method")
#     APP_META["last_chunks"] = chunks
#     APP_META["last_metas"] = metas
#     return {"status":"ok","chunks": len(chunks)}

# @app.post("/embed", response_model=EmbedResponse)
# async def embed_now(model_name: Optional[str] = Form("all-MiniLM-L6-v2")):
#     """
#     Embed last chunks and store embeddings to memory store.
#     """
#     chunks = APP_META.get("last_chunks")
#     if not chunks:
#         raise HTTPException(status_code=400, detail="No chunks available. Run /process or /chunk first.")
#     model, emb_arr = embed_texts(chunks, model_name)
#     APP_META["last_model"] = model
#     APP_META["last_embeddings"] = emb_arr
#     store_info = GLOBAL_STORE.add(chunks, emb_arr, APP_META.get("last_metas"))
#     APP_META["last_store_info"] = store_info
#     return EmbedResponse(status="ok", n_vectors=int(store_info["n_vectors"]))

# @app.post("/search")
# async def search(req: SearchRequest):
#     """
#     Search the memory store for the query (embedding generated using last model if available).
#     """
#     q = req.query
#     k = req.top_k
#     if APP_META.get("last_model") is not None:
#         try:
#             q_emb = APP_META["last_model"].encode([q])
#             q_arr = np.asarray(q_emb, dtype=np.float32)
#         except Exception as e:
#             logger.warning("Embedding query failed with model: %s", e)
#             rng = np.random.RandomState(abs(hash(q)) % (2**32))
#             dim = APP_META["last_embeddings"].shape[1] if APP_META["last_embeddings"] is not None and APP_META["last_embeddings"].ndim==2 else 256
#             q_arr = rng.rand(1, dim).astype(np.float32)
#     else:
#         rng = np.random.RandomState(abs(hash(q)) % (2**32))
#         dim = APP_META["last_embeddings"].shape[1] if APP_META["last_embeddings"] is not None and APP_META["last_embeddings"].ndim==2 else 256
#         q_arr = rng.rand(1, dim).astype(np.float32)

#     docs, dists, metas = GLOBAL_STORE.query(q_arr, k=k)
#     results = []
#     for i, doc in enumerate(docs):
#         results.append({
#             "text": doc,
#             "distance": float(dists[i]) if i < len(dists) else None,
#             "meta": metas[i] if i < len(metas) else None
#         })
#     return {"query": q, "results": results}

# @app.get("/status")
# async def status():
#     return {
#         "has_df": APP_META["last_df"] is not None,
#         "n_chunks": len(APP_META["last_chunks"]),
#         "n_vectors": APP_META["last_store_info"]["n_vectors"] if APP_META["last_store_info"] else 0
#     }
