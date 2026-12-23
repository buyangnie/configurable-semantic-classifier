"""Optional REST interface. Install the 'api' extra to use this module."""

from typing import Annotated, Literal

from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .classifier import Classifier, Score
from .client import DecisionError

NonEmpty = Annotated[str, Field(min_length=1, pattern=r"\S")]


class HistoryMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    role: Literal["user", "assistant"]
    content: NonEmpty


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    text: NonEmpty = Field(description="当前用户消息")
    history: list[NonEmpty] | list[HistoryMessage] = Field(
        default_factory=list,
        description="从早到晚的用户消息，或带角色的历史消息。两种格式不能混用。",
    )
    top_k: int | None = Field(default=None, ge=1, description="保留的候选数量，默认返回全部")


class ClassifyResponse(BaseModel):
    choice: str = Field(description="最终排名第一的意图编码")
    model_call_ms: float = Field(ge=0, description="模型 HTTP 请求的往返毫秒数")
    scores: list[Score] = Field(description="按分数从高到低排列的候选列表")


class ErrorResponse(BaseModel):
    error: Literal["invalid_request", "model_error", "provider_unavailable", "model_timeout"]
    model_call_ms: float | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]


_EXAMPLES = {
    "single": {
        "summary": "单轮分类",
        "value": {"text": "How much mobile data is left?", "top_k": 3},
    },
    "user_turns": {
        "summary": "多条用户历史",
        "value": {
            "text": "How about SMS?",
            "history": ["How much mobile data is left?", "And minutes?"],
            "top_k": 3,
        },
    },
    "conversation": {
        "summary": "包含助手回复的对话",
        "value": {
            "text": "And minutes?",
            "history": [
                {"role": "user", "content": "How much mobile data is left?"},
                {"role": "assistant", "content": "Your data balance is 2 GB."},
            ],
            "top_k": 3,
        },
    },
}


def create_app(classifier: Classifier | None = None) -> FastAPI:
    """Serve one configured classifier without retaining per-user state."""
    engine = classifier if classifier is not None else Classifier()
    app = FastAPI(title="Semantic Classifier", version="1.0.0", redoc_url=None)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(_request: Request, _error: RequestValidationError) -> JSONResponse:
        # Default validation details may include the user's conversation.
        return JSONResponse(ErrorResponse(error="invalid_request").model_dump(), status_code=422)

    @app.exception_handler(DecisionError)
    async def model_failure(_request: Request, exc: DecisionError) -> JSONResponse:
        if exc.model_call_ms is None:
            status, code = 503, "provider_unavailable"
        elif isinstance(exc.__cause__, TimeoutError):
            status, code = 504, "model_timeout"
        else:
            status, code = 502, "model_error"
        body = ErrorResponse(error=code, model_call_ms=exc.model_call_ms)
        return JSONResponse(body.model_dump(), status_code=status)

    @app.get("/health", summary="检查分类服务进程，不调用模型")
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post(
        "/v1/classify",
        response_model=ClassifyResponse,
        summary="识别当前消息的意图",
        responses={
            422: {"model": ErrorResponse, "description": "请求格式或字段无效"},
            502: {"model": ErrorResponse, "description": "模型请求失败或响应无效"},
            503: {"model": ErrorResponse, "description": "模型鉴权配置不可用"},
            504: {"model": ErrorResponse, "description": "模型连接或读取超时"},
        },
    )
    def classify(body: Annotated[ClassifyRequest, Body(openapi_examples=_EXAMPLES)]) -> dict:
        result = engine.classify(body.text, history=body.model_dump()["history"])
        return result.to_dict(top_k=body.top_k)

    return app
