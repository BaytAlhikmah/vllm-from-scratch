"""Serial OpenAI completions adapter for GuideLLM. Run from the repository root."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time
from uuid import uuid4

import torch
from transformers import AutoTokenizer
from nanovllm.engine.llm_engine import LLMEngine

MODEL = 'Qwen/Qwen3-1.7B'


def make_server(engine, port, tokenizer):
    torch.manual_seed(42)
    lock = threading.Lock()
    runner = engine.model_runner

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def setup(self):
            super().setup()
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def event(self, data):
            payload = data if isinstance(data, str) else json.dumps(data)
            self.wfile.write(('data: ' + payload + '\n\n').encode())
            self.wfile.flush()

        def do_GET(self):
            if self.path == '/health':
                self.reply(200, {'status': 'ready'})
                return
            if self.path == '/v1/models':
                self.reply(200, dict(object='list', data=[dict(id=MODEL, object='model', owned_by='local')]))
                return
            self.reply(404, {'error': 'Unknown endpoint'})

        def do_POST(self):
            if self.path != '/v1/completions':
                self.reply(404, {'error': 'Unknown endpoint'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 1_000_000:
                    raise ValueError('Invalid body length')
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError('Expected a JSON object')
                prompt, limit = data['prompt'], data['max_tokens']
                ignore = data.get('ignore_eos', False)
                options = data.get('stream_options', {})
                if (not isinstance(prompt, str) or not prompt or type(limit) is not int
                    or not 1 <= limit <= 128 or type(ignore) is not bool
                    or data.get('model') != MODEL or data.get('stream') is not True
                    or data.get('temperature', 0.6) != 0.6 or data.get('n', 1) != 1
                    or data.get('stop') is not None or not isinstance(options, dict)):
                    raise ValueError('Use streaming text completions, this model, temperature 0.6, and n=1')
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                if not ids or len(ids) + limit > runner.config.max_position_embeddings:
                    raise ValueError('Invalid prompt length')
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, {'error': {'message': str(exc), 'type': 'invalid_request_error'}})
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            response_id, created = 'cmpl-' + uuid4().hex, int(time.time())
            def chunk(choices, usage=None):
                result = dict(id=response_id, object='text_completion', created=created,
                              model=MODEL, choices=choices)
                if usage is not None: result['usage'] = usage
                return result
            def usage(count):
                return dict(prompt_tokens=len(ids), completion_tokens=count, total_tokens=len(ids)+count)
            try:
                with lock:
                    generated, emitted = [], ''
                    for token in engine.generate(ids, limit, ignore):
                        generated.append(token)
                        decoded = tokenizer.decode(generated, skip_special_tokens=False,
                                                   clean_up_tokenization_spaces=False)
                        # Hold incomplete UTF-8 bytes until the text is valid.
                        if decoded.endswith('\ufffd'): continue
                        text = decoded[len(emitted):]
                        emitted = decoded
                        self.event(chunk([dict(index=0, text=text, finish_reason=None)]))
                    decoded = tokenizer.decode(generated, skip_special_tokens=False,
                                               clean_up_tokenization_spaces=False)
                    if decoded != emitted:
                        self.event(chunk([dict(index=0, text=decoded[len(emitted):], finish_reason=None)]))
                    reason = 'length' if len(generated) == limit else 'stop'
                    self.event(chunk([dict(index=0, text='', finish_reason=reason)]))
                    if options.get('include_usage'):
                        self.event(chunk([], usage(len(generated))))
                    self.event('[DONE]')
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self.event({'error': {'message': str(exc), 'type': 'server_error'}})

    class HTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
    return HTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--port', type=int, default=18080)
    args = parser.parse_args()
    engine = LLMEngine(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    server = make_server(engine, args.port, tokenizer)
    print(f'Commit 0 listening on 127.0.0.1:{server.server_port}', flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__ == '__main__': main()
