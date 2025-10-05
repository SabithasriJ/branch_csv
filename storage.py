# app/storage.py
from .core import SimpleMemoryStore

# single global store instance used by API (simple)
GLOBAL_STORE = SimpleMemoryStore()
