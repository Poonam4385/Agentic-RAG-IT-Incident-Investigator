
"""Read-only dashboard endpoints backed by existing application services."""
import json
from fastapi import APIRouter, HTTPException, Query
from app.mcp_client.multi_server_client import MultiServerMCPClient

router = APIRouter(tags=["dashboard"])


@router.get("/mcp/status")
async def mcp_status():
    try:
        async with MultiServerMCPClient() as client:
            connections = await client.connect_all()
            tools = await client.discover_all_tools()
            servers = []
            for name, info in connections.items():
                discovered = [
                    {
                        "name": item.get("name"),
                        "description": item.get("description"),
                        "inputSchema": item.get("input_schema"),
                    }
                    for item in tools.values()
                    if item.get("server") == name
                ]
                servers.append({
                    "name": name,
                    "server_name": name,
                    "status": "connected" if info.get("connected") else "disconnected",
                    "transport": "stdio",
                    "tools": discovered,
                    "error": info.get("error"),
                })
            return {"servers": servers, "total_tools": len(tools)}
    except Exception as exc:
        raise HTTPException(503, detail=f"MCP discovery unavailable: {type(exc).__name__}") from exc


@router.get("/metrics")
async def service_metrics(service: str = Query(default="", max_length=150)):
    try:
        async with MultiServerMCPClient() as client:
            await client.connect_all()
            registry = await client.discover_all_tools()
            entry = registry.get("metrics__get_metrics_by_service")
            if not entry:
                raise HTTPException(503, detail="Metrics MCP tool is not available.")

            schema = entry.get("input_schema") or {}
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            args = {}

            for field in ("service", "service_name", "service_id"):
                if field in properties:
                    args[field] = service
                    break

            missing = [name for name in required if name not in args]
            if missing:
                raise HTTPException(
                    503,
                    detail="Metrics tool requires additional inputs: " + ", ".join(missing),
                )

            response = await client.call_tool("metrics", "get_metrics_by_service", args)

            if response.get("is_error") or response.get("isError"):
                raise HTTPException(503, detail="Metrics MCP tool returned an error.")

            def find_records(value, depth=0):
                """Extract all timestamped metrics from MCP responses."""
                if depth > 6:
                    return []

                if isinstance(value, dict):
                    if isinstance(value.get("timestamp"), str):
                        return [value]

                    if isinstance(value.get("text"), str):
                        try:
                            return find_records(json.loads(value["text"]), depth + 1)
                        except (ValueError, TypeError):
                            return []

                    for key in ("structured_content", "metrics", "records", "data", "results", "samples", "content"):
                        if key in value:
                            records = find_records(value[key], depth + 1)
                            if records:
                                return records
                    return []

                if isinstance(value, list):
                    records = []
                    for entry in value:
                        records.extend(find_records(entry, depth + 1))
                    return records

                return []

            records = find_records(response)
            if not records:
                raise HTTPException(
                    503,
                    detail="Metrics MCP response contained no timestamped records.",
                )

            records.sort(key=lambda record: str(record.get("timestamp", "")))

            if service:
                records = [
                    item for item in records
                    if not item.get("service")
                    or str(item.get("service")).lower() == service.lower()
                ]
            numeric_fields = (
                "cpu_usage_percent", "memory_usage_percent",
                "request_count", "error_count", "avg_latency_ms",
                "active_connections", "db_connections", "disk_usage_percent",
            )
            for record in records:
                for field in numeric_fields:
                    value = record.get(field)
                    if isinstance(value, str) and value.strip():
                        try:
                            record[field] = float(value)
                        except ValueError:
                            pass
            return {"metrics": records}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            503, detail=f"Metrics retrieval unavailable: {type(exc).__name__}"
        ) from exc


@router.get("/rag/status")
async def rag_status():
    """Read actual indexed knowledge statistics from existing ChromaDB."""
    from fastapi.concurrency import run_in_threadpool

    def read_status():
        import chromadb
        from app.rag.vector_store import DATABASE_DIRECTORY, COLLECTION_NAME
        from app.rag.embedding import EMBEDDING_MODEL

        database_file = DATABASE_DIRECTORY / "chroma.sqlite3"
        if not database_file.is_file():
            raise FileNotFoundError("ChromaDB database is unavailable.")

        client = chromadb.PersistentClient(path=str(DATABASE_DIRECTORY))
        collection = client.get_collection(name=COLLECTION_NAME)

        count = collection.count()
        sample = collection.get(
            limit=min(count, 20),
            include=["documents", "metadatas"],
        ) if count else {"ids": [], "documents": [], "metadatas": []}

        documents = []
        for index, doc_id in enumerate(sample.get("ids", [])):
            metadata = (sample.get("metadatas") or [])[index] or {}
            content = (sample.get("documents") or [])[index] or ""

            documents.append({
                "id": str(doc_id),
                "title": metadata.get("title") or metadata.get("incident_id") or str(doc_id),
                "incident_id": metadata.get("incident_id"),
                "service": metadata.get("service") or metadata.get("service_name"),
                "severity": metadata.get("severity"),
                "preview": str(content)[:300],
            })

        return {
            "status": "ready",
            "document_count": count,
            "embedding_model": EMBEDDING_MODEL,
            "vector_database": "ChromaDB",
            "vector_database_status": "connected",
            "collection_name": COLLECTION_NAME,
            "ingestion_status": "indexed" if count > 0 else "empty",
            "documents": documents,
            "message": "Statistics read from the existing persistent ChromaDB collection.",
        }

    try:
        return await run_in_threadpool(read_status)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"RAG collection status unavailable: {type(exc).__name__}",
        ) from exc
