# app/schemas.py
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class ProcessResponse(BaseModel):
    status: str
    rows: int
    cols: int
    chunks_count: int
    sample_chunks: Optional[List[str]] = None

class ChunkRequest(BaseModel):
    method: str = Field(
        ..., 
        description="Chunking method: 'semantic_cluster', 'recursive_kv', 'fixed_row', 'document_based'"
    )
    params: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Method-specific parameters"
    )
    conversion_map: Optional[Dict[str, str]] = Field(
        default_factory=dict,
        description="Column type conversion map"
    )

class EmbedResponse(BaseModel):
    status: str
    n_vectors: int

class SearchRequest(BaseModel):
    query: str = Field(..., description="Search query text")
    top_k: int = Field(default=5, ge=1, le=100, description="Number of results to return")

class BatchProcessRequest(BaseModel):
    chunk_method: str = Field(default="semantic_cluster")
    chunk_params: Optional[Dict[str, Any]] = None
    batch_size: int = Field(default=1000, ge=100, le=10000)
    model_name: str = Field(default="all-MiniLM-L6-v2")

class ProcessingStatus(BaseModel):
    status: str = Field(..., description="Status: 'processing', 'completed', 'failed', 'not_found'")
    stage: Optional[str] = Field(None, description="Current processing stage")
    progress: Optional[int] = Field(None, description="Current progress count")
    total: Optional[int] = Field(None, description="Total items to process")
    result: Optional[Dict[str, Any]] = Field(None, description="Final result when completed")
    error: Optional[str] = Field(None, description="Error message if failed")
    task_id: Optional[str] = Field(None, description="Task identifier")

class SearchResult(BaseModel):
    text: str
    distance: Optional[float] = None
    meta: Optional[Dict[str, Any]] = None
    rank: int

class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total_results: int

class StatsResponse(BaseModel):
    has_dataframe: bool
    dataframe_shape: Optional[List[int]] = None
    n_chunks: int
    n_vectors: int
    embedding_dim: Optional[int] = None
    has_model: bool
    active_tasks: int



# # app/schemas.py
# from typing import List, Optional, Dict, Any
# from pydantic import BaseModel

# class ProcessResponse(BaseModel):
#     status: str
#     rows: int
#     cols: int
#     chunks_count: int
#     sample_chunks: Optional[List[str]]

# class ChunkRequest(BaseModel):
#     method: str  # 'semantic_cluster','recursive_kv','fixed_row','document_based'
#     params: Optional[Dict[str, Any]] = {}
#     conversion_map: Optional[Dict[str, str]] = {}

# class EmbedResponse(BaseModel):
#     status: str
#     n_vectors: int

# class SearchRequest(BaseModel):
#     query: str
#     top_k: int = 5
