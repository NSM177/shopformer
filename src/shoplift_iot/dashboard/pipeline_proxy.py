"""Router proxy từ Dashboard sang Pipeline Service (cổng 8001)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None

MJPEG_MEDIA_TYPE = "multipart/x-mixed-replace; boundary=frame"


def build_pipeline_router(service_url: str) -> APIRouter:
    router = APIRouter()
    base = service_url.rstrip("/")

    @router.get("/api/pipeline/stream/{cam_id}.mjpg")
    async def proxy_pipeline_stream(cam_id: str) -> StreamingResponse:
        """Phát MJPEG trực tiếp từ pipeline qua Dashboard."""
        if httpx is None:
            raise HTTPException(status_code=503, detail="Thư viện httpx chưa được cài đặt.")
        stream_url = f"{base}/stream/{cam_id}.mjpg"

        async def _iter_mjpeg():
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("GET", stream_url) as resp:
                    async for chunk in resp.aiter_bytes(chunk_size=4096):
                        yield chunk

        return StreamingResponse(_iter_mjpeg(), media_type=MJPEG_MEDIA_TYPE)

    @router.api_route("/api/pipeline/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def proxy_to_pipeline(subpath: str, request: Request) -> Response:
        """Chuyển tiếp REST từ Dashboard sang Pipeline Service."""
        if httpx is None:
            raise HTTPException(
                status_code=503,
                detail="Thư viện httpx chưa được cài đặt trong môi trường dashboard. Hãy gọi trực tiếp tới cổng 8001.",
            )
        target_url = f"{base}/api/{subpath}"
        if request.url.query:
            target_url += f"?{request.url.query}"
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
        body = await request.body()
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.request(request.method, target_url, headers=headers, content=body)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Không kết nối được dịch vụ pipeline tại {target_url}: {exc}",
            ) from exc
        resp_headers = {k: v for k, v in resp.headers.items() if k.lower() not in ("content-encoding", "content-length")}
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=resp_headers,
            media_type=resp.headers.get("content-type"),
        )

    return router
