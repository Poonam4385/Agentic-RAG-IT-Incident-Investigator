from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from app.rag.retriever import retrieve_documents

router = APIRouter(prefix='/rag', tags=['historical-knowledge'])

@router.get('/search')
async def search(query: str = Query(min_length=1, max_length=500), top_k: int = Query(default=5, ge=1, le=20)):
    try:
        documents = await run_in_threadpool(retrieve_documents, query, top_k)
        return {'results': documents}
    except Exception as exc:
        raise HTTPException(status_code=503, detail='Historical retrieval is currently unavailable') from exc

