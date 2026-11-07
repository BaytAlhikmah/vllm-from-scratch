"""Serve one complete request at a time through an OpenAI completions endpoint."""
import argparse
import asyncio
from contextlib import closing
import json
import time
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
import torch
from transformers import AutoTokenizer
import uvicorn

from nanovllm.engine.llm_engine import LLMEngine

MODEL = 'Qwen/Qwen3-1.7B'


class CompletionRequest(BaseModel):
    model: Literal['Qwen/Qwen3-1.7B'] = MODEL
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(gt=0, le=128, strict=True)
    stream: Literal[True] = True
    ignore_eos: bool = False
    stream_options: dict[str, bool] = Field(default_factory=dict)
    temperature: float = Field(default=0.6, ge=0.6, le=0.6)
    n: Literal[1] = 1
    stop: None = None


def create_app(engine, tokenizer):
    torch.manual_seed(42)
    app = FastAPI()
    lock = asyncio.Lock()

    @app.get('/health')
    def health():
        return {'status': 'ready'}

    @app.get('/v1/models')
    def models():
        return {'object': 'list', 'data': [{'id': MODEL, 'object': 'model', 'owned_by': 'local'}]}

    @app.post('/v1/completions')
    def complete(request: CompletionRequest):
        ids = tokenizer.encode(request.prompt, add_special_tokens=False)
        if len(ids) + request.max_tokens > engine.model_runner.config.max_position_embeddings:
            raise HTTPException(400, 'Prompt and output exceed the context limit')
        response_id, created = 'cmpl-' + uuid4().hex, int(time.time())

        def event(text=None, finish_reason=None, usage=None):
            choices = [] if text is None else [dict(index=0, text=text, finish_reason=finish_reason)]
            return 'data: ' + json.dumps(dict(id=response_id, object='text_completion',
                created=created, model=MODEL, choices=choices, usage=usage)) + '\n\n'

        async def stream():
            # The model belongs to this request until all its tokens are generated.
            async with lock:
                generated, emitted = [], ''
                with closing(engine.generate(ids, request.max_tokens, request.ignore_eos)) as tokens:
                    while (token := await run_in_threadpool(next, tokens, None)) is not None:
                        generated.append(token)
                        text = tokenizer.decode(generated, clean_up_tokenization_spaces=False)
                        if text.endswith('\ufffd'):  # Wait for a complete UTF-8 character.
                            continue
                        yield event(text[len(emitted):])
                        emitted = text
                text = tokenizer.decode(generated, clean_up_tokenization_spaces=False)
                if text != emitted:
                    yield event(text[len(emitted):])
                reason = 'length' if len(generated) == request.max_tokens else 'stop'
                yield event('', finish_reason=reason)
                if request.stream_options.get('include_usage'):
                    yield event(usage=dict(prompt_tokens=len(ids), completion_tokens=len(generated),
                                           total_tokens=len(ids)+len(generated)))
                yield 'data: [DONE]\n\n'

        return StreamingResponse(stream(), media_type='text/event-stream')

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--port', type=int, default=18080)
    args = parser.parse_args()
    engine = LLMEngine(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    uvicorn.run(create_app(engine, tokenizer), host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
