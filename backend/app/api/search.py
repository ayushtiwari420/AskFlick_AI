
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from uuid import UUID

from app.services.retrieval_service import retrieve_documents


router = APIRouter(prefix="/search", tags=["Search"])


# Request body validation
class SearchRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=2000
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=20
    )

    document_id: UUID | None = None


@router.post("/")
def semantic_search(request: SearchRequest):

    try:
        response = retrieve_documents(
            query=request.query,
            document_id=(
                str(request.document_id)
                if request.document_id
                else None
            ),
            top_k=request.top_k
        )
        results = response.to_legacy_results()

        return {
            "query": request.query,
            "total_results": len(results),
            "results": results
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Failed to perform semantic search."
        )
