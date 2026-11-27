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
from nanovllm.sampling_params import SamplingParams

MODEL = 'Qwen/Qwen3-1.7B'


# Define the request fields and their limits.
class CompletionRequest(BaseModel):
    model: Literal['Qwen/Qwen3-1.7B'] = MODEL
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(gt=0, le=128, strict=True)
    stream: Literal[True] = True
    ignore_eos: bool = False
    stream_options: dict[str, bool] = Field(default_factory=dict)
    temperature: float = Field(default=0.6, gt=1e-10)
    n: Literal[1] = 1
    stop: None = None


def create_app(engine, tokenizer):
    # Use a fixed seed and one lock for model access.
    torch.manual_seed(42)
    app = FastAPI()
    lock = asyncio.Lock()

    @app.get('/health')
    def health():
        # Report that the loaded server is ready.
        return {'status': 'ready'}

    @app.get('/v1/models')
    def models():
        # Return the model name for the benchmark client.
        return {'object': 'list', 'data': [{'id': MODEL, 'object': 'model', 'owned_by': 'local'}]}

    @app.post('/v1/completions')
    def complete(request: CompletionRequest):
        # Convert the prompt to tokens and check the configured context limit.
        ids = tokenizer.encode(request.prompt, add_special_tokens=False)
        if len(ids) + request.max_tokens > engine.config.max_model_len:
            raise HTTPException(400, 'Prompt and output exceed the context limit')
        # Package the per-request sampling controls for the engine.
        sampling_params = SamplingParams(
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            ignore_eos=request.ignore_eos,
        )
        # Use one response ID for all events in this stream.
        response_id, created = 'cmpl-' + uuid4().hex, int(time.time())

        def event(text=None, finish_reason=None, usage=None):
            # Format one text, completion, or usage event.
            choices = [] if text is None else [dict(index=0, text=text, finish_reason=finish_reason)]
            return 'data: ' + json.dumps(dict(id=response_id, object='text_completion',
                created=created, model=MODEL, choices=choices, usage=usage)) + '\n\n'

        async def stream():
            # Keep the model lock for the complete request because the KV cache holds one request.
            async with lock:
                generated, emitted = [], ''
                # Close the token generator if the client disconnects so the KV cache is reset.
                with closing(engine.generate(ids, sampling_params)) as tokens:
                    # Run each model step outside the HTTP event loop.
                    while (token := await run_in_threadpool(next, tokens, None)) is not None:
                        generated.append(token)
                        text = tokenizer.decode(generated, clean_up_tokenization_spaces=False)
                        # Wait for a complete UTF-8 character.
                        if text.endswith('\ufffd'):
                            continue
                        # Send only the text added by this step.
                        yield event(text[len(emitted):])
                        emitted = text
                # Send any text that remains after generation stops.
                text = tokenizer.decode(generated, clean_up_tokenization_spaces=False)
                if text != emitted:
                    yield event(text[len(emitted):])
                # Report the stop reason and requested token counts.
                reason = 'length' if len(generated) == request.max_tokens else 'stop'
                yield event('', finish_reason=reason)
                if request.stream_options.get('include_usage'):
                    yield event(usage=dict(prompt_tokens=len(ids), completion_tokens=len(generated),
                                           total_tokens=len(ids)+len(generated)))
                # Mark the end of the event stream.
                yield 'data: [DONE]\n\n'

        # Send events as the model produces them.
        return StreamingResponse(stream(), media_type='text/event-stream')

    return app


def main():
    # Read the model path and local server port.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--port', type=int, default=18080)
    args = parser.parse_args()
    # Allow 4,096 prompt tokens plus output tokens while keeping Config's upstream default at 4,096.
    engine = LLMEngine(args.model_path, max_model_len=8192)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    uvicorn.run(create_app(engine, tokenizer), host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
