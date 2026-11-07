"""Check serial generation, streamed requests, and model parity before timing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.model_runner import ModelRunner
from benchmarks.server import MODEL, make_server


def call(url, data=None):
    body = None if data is None else json.dumps(data).encode()
    with urlopen(Request(url, data=body, headers={'Content-Type': 'application/json'}), timeout=30) as response:
        return json.load(response)


def completion(url, prompt, limit):
    body = dict(model=MODEL, prompt=prompt, max_tokens=limit, stream=True, ignore_eos=True,
                stream_options=dict(include_usage=True, continuous_usage_stats=True))
    events = []
    with urlopen(Request(url+'/v1/completions', data=json.dumps(body).encode(),
                 headers={'Content-Type': 'application/json'}), timeout=120) as response:
        assert response.headers.get_content_type() == 'text/event-stream'
        for line in response:
            if not line.startswith(b'data: '): continue
            payload = line[6:].strip()
            if payload == b'[DONE]': break
            event = json.loads(payload)
            assert 'error' not in event, event
            events.append(event)
        else: raise AssertionError('Missing stream terminator')
    assert len({event['id'] for event in events}) == 1
    assert events[-1]['choices'] == []
    assert events[-1]['usage']['completion_tokens'] == limit
    choices = [choice for event in events for choice in event['choices']]
    assert choices[-1]['finish_reason'] == 'length'
    return ''.join(choice['text'] for choice in choices)


def upstream_model(path, config, model_path):
    """Execute pinned upstream operators eagerly, with the same uncached attention.

    This isolates model/loader fidelity from the attention-backend experiment.
    Source files remain unchanged. No FlashAttention build is required.
    """
    import sys
    import types
    from unittest.mock import patch
    root=Path(path)
    import subprocess
    pin='bb823b3e06983d71485a8e1f23715ebd87d98ef8'
    assert subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==pin
    assert not subprocess.check_output(['git','-C',str(root),'diff','HEAD','--','nanovllm'],text=True)
    prefix='reference_nanovllm'
    for name in ['', '.utils', '.layers', '.models']:
        package=types.ModuleType(prefix+name);package.__path__=[]
        sys.modules[prefix+name]=package
    from nanovllm.layers.attention import Attention
    attention=types.ModuleType(prefix+'.layers.attention')
    attention.Attention=lambda num_heads,head_dim,scale,num_kv_heads: Attention(scale)
    sys.modules[attention.__name__]=attention
    for name in ['utils.context','utils.loader','layers.activation','layers.layernorm',
                 'layers.rotary_embedding','layers.linear','layers.embed_head','models.qwen3']:
        file=root/'nanovllm'/Path(*name.split('.')).with_suffix('.py')
        source=file.read_text().replace('from nanovllm.', 'from reference_nanovllm.')
        source=source.replace('    @torch.compile\n','')
        module=types.ModuleType(prefix+'.'+name)
        sys.modules[module.__name__]=module
        exec(compile(source,str(file),'exec'),module.__dict__)
    previous=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with patch('torch.distributed.get_rank',return_value=0), patch('torch.distributed.get_world_size',return_value=1):
            with torch.device('cuda'):
                model=sys.modules[prefix+'.models.qwen3'].Qwen3ForCausalLM(config)
            sys.modules[prefix+'.utils.loader'].load_model(model,model_path)
    finally: torch.set_default_dtype(previous)
    return model.eval(),sys.modules[prefix+'.utils.context']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-path',required=True)
    p.add_argument('--upstream',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    # Observe the generation contract independently of model probabilities.
    seen=[]
    def run(ids): seen.append(list(ids));return 5
    control=LLMEngine.__new__(LLMEngine)
    control.model_runner=SimpleNamespace(config=SimpleNamespace(eos_token_id=5),run=run)
    assert list(control.generate([1,2],3,True))==[5,5,5]
    assert seen==[[1,2],[1,2,5],[1,2,5,5]]
    assert list(control.generate([1],4,False))==[5]
    comparisons=[]
    for dtype in [torch.float32,torch.bfloat16]:
        runner=ModelRunner(args.model_path,dtype=dtype)
        hf=AutoModelForCausalLM.from_pretrained(args.model_path,dtype=dtype,
            attn_implementation='sdpa',local_files_only=True).cuda().eval()
        for length in [1,7,32]:
            ids=torch.randint(runner.config.vocab_size,(length,),generator=torch.Generator().manual_seed(length)).cuda()
            for _ in range(4):
                with torch.inference_mode():
                    expected=hf(ids[None],use_cache=False).logits[:,-1]
                    actual=runner.run_model(ids,torch.arange(len(ids),device='cuda'))
                error=(actual.float()-expected.float())
                relative_rms=(error.square().mean().sqrt()/expected.float().square().mean().sqrt()).item()
                cosine=torch.nn.functional.cosine_similarity(actual.float(),expected.float()).item()
                if dtype==torch.float32:
                    torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-4)
                    assert torch.equal(actual.argmax(-1),expected.argmax(-1))
                else:
                    # Different residual rounding in the upstream model must be visible.
                    print(f"BF16 length={len(ids)} relative_rms={relative_rms:.6f} cosine={cosine:.6f}",flush=True)
                comparisons.append(dict(dtype=str(dtype),length=len(ids),max_abs_error=error.abs().max().item(),
                    relative_rms=relative_rms,cosine=cosine,
                    argmax_equal=torch.equal(actual.argmax(-1),expected.argmax(-1))))
                ids=torch.cat((ids,expected.argmax(-1)))
        del hf,runner
    engine=LLMEngine(args.model_path);runner=engine.model_runner
    original,context=upstream_model(args.upstream,runner.config,args.model_path)
    fidelity=[]
    for length in [1,7,32]:
        ids=torch.randint(runner.config.vocab_size,(length,),generator=torch.Generator().manual_seed(length)).cuda()
        with torch.inference_mode():
            positions=torch.arange(length,device='cuda')
            context.set_context(True,cu_seqlens_q=torch.tensor([0,length],device='cuda',dtype=torch.int32))
            expected=original.compute_logits(original(ids,positions))
            actual=runner.run_model(ids,positions)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        fidelity.append(dict(length=length,max_abs_error=(actual-expected).abs().max().item()))
    del original
    # Check concurrent HTTP callers share only one active generator.
    native_generate=engine.generate
    active=0
    def checked(*args):
        nonlocal active
        active+=1
        assert active==1,'Concurrent model execution'
        try: yield from native_generate(*args)
        finally: active-=1
    engine.generate=checked
    tokenizer=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    server=make_server(engine,0,tokenizer)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    url=f'http://127.0.0.1:{server.server_port}'
    try:
        assert call(url+'/v1/models')['data'][0]['id']==MODEL
        with ThreadPoolExecutor(max_workers=3) as clients:
            rows=list(clients.map(lambda _:completion(url,'Explain a request queue.',3),range(6)))
        assert all(rows),rows
        # Token byte fragments must form valid text when the stream is joined.
        unicode_text='Hello 你好🙂'
        unicode_ids=tokenizer.encode(unicode_text,add_special_tokens=False)
        engine.generate=lambda *args: iter(unicode_ids)
        assert completion(url,'Unicode check.',len(unicode_ids))==unicode_text
        engine.generate=checked
        try:
            call(url+'/v1/completions',dict(model=MODEL,prompt='',max_tokens=3,stream=True))
        except HTTPError as exc: assert exc.code==400
        else: raise AssertionError('Invalid request was accepted')
    finally:
        server.shutdown();server.server_close()
    result=dict(model=runner.metadata,full_history=True,eos_stop=True,serial_http=True,
        streamed_requests=6,comparisons=comparisons,upstream_bf16=fidelity,
        argmax_agreement=sum(r['argmax_equal'] for r in comparisons),
        fp32_tolerance=dict(atol=1e-4,rtol=1e-4),
        bf16_comparison="Informational drift versus HF; FP32 is the independent numerical gate")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(f"PASS: FP32 parity and serial HTTP; {result['argmax_agreement']}/{len(comparisons)} argmax matches; BF16 drift recorded",flush=True)


if __name__=='__main__':main()
