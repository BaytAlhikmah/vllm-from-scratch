"""Serial streaming HTTP wrapper for commit 0. Run from the repository root."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
import torch
from nanovllm.engine.llm_engine import LLMEngine


def memory():
    return dict(allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def make_server(engine, port):
    lock = threading.Lock()
    runner = engine.model_runner
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True))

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

        def do_GET(self):
            if self.path != '/metadata':
                self.reply(404, {'error': 'Unknown endpoint'})
                return
            self.reply(200, dict(stage='00-serial-uncached', commit=commit, dirty=dirty,
                python=sys.version, model=runner.metadata, vocab_size=runner.config.vocab_size,
                source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for folder in ['nanovllm','benchmarks'] for p in (root/folder).rglob('*.py')},
                max_context=runner.config.max_position_embeddings, max_new_tokens=128,
                memory=memory()))

        def do_POST(self):
            if self.path == '/reset-metrics':
                with lock:
                    torch.manual_seed(42)
                    torch.cuda.reset_peak_memory_stats()
                self.reply(200, {'reset': True})
                return
            if self.path != '/generate':
                self.reply(404, {'error': 'Unknown endpoint'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 1_000_000:
                    raise ValueError('Invalid body length')
                data = json.loads(self.rfile.read(length))
                ids, limit, ignore = data['token_ids'], data['max_new_tokens'], data.get('ignore_eos', True)
                if (not isinstance(ids, list) or not ids or type(limit) is not int
                    or not 1 <= limit <= 128 or type(ignore) is not bool
                    or any(type(t) is not int or not 0 <= t < runner.config.vocab_size for t in ids)
                    or len(ids) + limit > runner.config.max_position_embeddings):
                    raise ValueError('Invalid tokens or output limit')
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, {'error': str(exc)})
                return
            self.send_response(200)
            self.send_header('Content-Type', 'application/x-ndjson')
            self.end_headers()
            accepted = time.perf_counter()
            try:
                with lock:
                    started = time.perf_counter()
                    count = 0
                    for token in engine.generate(ids, limit, ignore):
                        self.wfile.write(json.dumps(dict(type='token', token_id=token)).encode() + b'\n')
                        self.wfile.flush()
                        count += 1
                    done = dict(type='done', output_tokens=count,
                                queue_seconds=started-accepted,
                                service_seconds=time.perf_counter()-started)
                    self.wfile.write(json.dumps(done).encode() + b'\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self.wfile.write(json.dumps(dict(type='error', message=str(exc))).encode() + b'\n')
                self.wfile.flush()

    class HTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
    return HTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    engine = LLMEngine(args.model_path)
    server = make_server(engine, args.port)
    print(f'Commit 0 listening on 127.0.0.1:{args.port}', flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__ == '__main__': main()
