"""GLM adapter. Credentials stay in env or the user-designated local example.
Only public messages are sent. Reasoning content is never retained as history.
"""
import ast
import json
import os
import threading
import time
from pathlib import Path
from .agents import messages

USAGE_LEDGER_LOCK = threading.Lock()


def provider_usage_details(usage):
    """Preserve token/cache/cost metadata, never the response reasoning text."""
    if hasattr(usage, 'model_dump'):
        return usage.model_dump(mode='json')
    # Lightweight fixtures and SDK-compatible objects without Pydantic.
    result = {key: getattr(usage, key, None) for key in
              ('prompt_tokens', 'completion_tokens', 'total_tokens')}
    for key in ('prompt_tokens_details', 'completion_tokens_details'):
        detail = getattr(usage, key, None)
        if detail is not None:
            result[key] = {name: getattr(detail, name) for name in
                           ('cached_tokens', 'reasoning_tokens') if hasattr(detail, name)}
    return result


def append_usage_ledger(path, record):
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with USAGE_LEDGER_LOCK, path.open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def connection(source):
    if os.getenv('GENCAT_API_KEY'):
        return {'api_key':os.environ['GENCAT_API_KEY'],'base_url':os.environ.get('GENCAT_API_BASE_URL','https://api.gpugeek.com/v1')}
    # Parse literals only; never execute the example or echo its credentials.
    tree=ast.parse(Path(source).read_text())
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='OpenAI')
    return {k.arg:ast.literal_eval(k.value) for k in call.keywords if k.arg in ('api_key','base_url')}


class GLMAgent:
    def __init__(self,source,model):
        from openai import OpenAI
        cfg=connection(source)
        self.client=OpenAI(**cfg,max_retries=0,timeout=120)
        self.model=model; self.base_url=cfg['base_url']
        self.usage_ledger=os.getenv('GENCAT_API_USAGE_LEDGER')
    def act(self,state):
        return self.act_conversation(messages(state))
    def act_conversation(self,conversation):
        from openai import APIStatusError,APIConnectionError,APITimeoutError
        start=time.perf_counter(); failures=[]
        for attempt in range(4):
            try:
                response=self.client.chat.completions.create(
                    model=self.model,messages=conversation,temperature=0,max_tokens=1024,
                    extra_body={'thinking':{'type':'enabled'},'reasoning_effort':'low'})
                break
            except (APIStatusError,APIConnectionError,APITimeoutError) as exc:
                status=getattr(exc,'status_code',None)
                failures.append({'type':type(exc).__name__,'status':status,'usage':'unavailable'})
                append_usage_ledger(getattr(self,'usage_ledger',None),
                    {'event':'transport_failure','requested_model':self.model,'status':status,
                     'error_type':type(exc).__name__,'usage':'unavailable','attempt':attempt})
                if attempt==3 or (status is not None and status not in (408,429) and status<500):
                    raise RuntimeError(f'GLM request failed: {type(exc).__name__}, status={status}; billing usage unavailable') from None
                time.sleep(2**attempt)
        choice=response.choices[0]; message=choice.message
        usage=response.usage
        if usage is None: raise RuntimeError('GLM response missing usage; abort accounting rather than assume zero')
        provider_usage=provider_usage_details(usage)
        append_usage_ledger(getattr(self,'usage_ledger',None),
            {'event':'response_usage','requested_model':self.model,'response_model':response.model,
             'request_id':response.id,'provider_usage':provider_usage})
        details=usage.completion_tokens_details
        reasoning=details.reasoning_tokens if details else None
        reasoning_present=bool(getattr(message,'reasoning_content',None))
        if response.model!=self.model: raise RuntimeError(f'GLM model mismatch: requested {self.model}, returned {response.model}')
        return message.content or '',{
            'prompt_tokens':usage.prompt_tokens,'completion_tokens':usage.completion_tokens,
            'reasoning_tokens':reasoning,'latency_s':time.perf_counter()-start,
            'thinking_mode':'on','thinking_effective':'reasoning_observed' if reasoning_present or reasoning else 'not_observed_this_call',
            'reasoning_effort_requested':'low','max_output_tokens':1024,'api_cost':None,
            'provider':self.base_url,'requested_model':self.model,'response_model':response.model,
            'model_revision':'provider did not report immutable revision','finish_reason':choice.finish_reason,
            'request_id':response.id,'transport_failures':failures,
            'provider_usage':provider_usage,
            'reasoning_content_present':reasoning_present}
