"""Configurable OpenAI-compatible teacher; credentials and reasoning stay out of data."""
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time


class APITeacher:
    def __init__(self, config, usage_ledger):
        from openai import OpenAI
        key = os.environ.get('GENCAT_API_KEY') or os.environ.get('OPENAI_API_KEY')
        if not key:
            raise ValueError('Set GENCAT_API_KEY (use EMPTY for a local server without authentication)')
        self.config = copy.deepcopy(config)
        self.client = OpenAI(api_key=key, base_url=config['base_url'], max_retries=0,
                             timeout=config.get('timeout_seconds', 120))
        self.ledger = Path(usage_ledger)
        self.lock = threading.Lock()
        self.context = threading.local()

    def record(self, event):
        event = dict(observed_utc=datetime.now(timezone.utc).isoformat(),
                     **getattr(self.context, 'value', {}), **event)
        with self.lock, self.ledger.open('a') as stream:
            stream.write(json.dumps(event, ensure_ascii=False)+'\n')

    def act_conversation(self, conversation):
        from openai import APIStatusError, APIConnectionError, APITimeoutError
        started = time.perf_counter()
        failures = []
        for attempt in range(4):
            try:
                response = self.client.chat.completions.create(
                    model=self.config['model'], messages=conversation,
                    **copy.deepcopy(self.config['request']))
                break
            except (APIStatusError, APIConnectionError, APITimeoutError) as exc:
                status = getattr(exc, 'status_code', None)
                failure = dict(error_type=type(exc).__name__, status=status, usage='unavailable')
                failures.append(failure)
                self.record(dict(event='transport_failure', **failure))
                if attempt == 3 or (status is not None and status not in (408, 429) and status < 500):
                    raise RuntimeError(f'Teacher API failed: {type(exc).__name__}, status={status}; usage unavailable') from None
                time.sleep(2**attempt)
        if response.usage is None:
            self.record(dict(event='response_without_usage', request_id=response.id))
            raise RuntimeError('API omitted usage; refusing to assume zero token cost')
        usage = response.usage.model_dump(mode='json')
        self.record(dict(event='response_usage', request_id=response.id,
                         requested_model=self.config['model'], response_model=response.model,
                         provider_usage=usage))
        expected = self.config.get('expected_response_model')
        if expected and response.model != expected:
            raise RuntimeError('Response model differs from configured expected_response_model')
        if not response.choices:
            raise RuntimeError('API returned no choices; usage retained in ledger')
        choice = response.choices[0]
        message = choice.message
        reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
        observed_reasoning = bool(getattr(message, 'reasoning_content', None)) or bool(reasoning)
        if self.config['thinking_mode'] == 'off' and observed_reasoning:
            raise RuntimeError('API returned reasoning while thinking_mode=off; fix request settings or declare the teacher mode as on')
        return message.content or '', dict(
            prompt_tokens=usage['prompt_tokens'], completion_tokens=usage['completion_tokens'],
            reasoning_tokens=reasoning, thinking_mode=self.config['thinking_mode'],
            thinking_effective='reasoning_observed' if observed_reasoning else 'no_reasoning_evidence_in_response',
            reasoning_content_present=observed_reasoning, provider_usage=usage,
            latency_s=time.perf_counter()-started, api_cost=None,
            requested_model=self.config['model'], response_model=response.model,
            model_revision='Provider model ID; immutable revision not reported',
            request_id=response.id, finish_reason=choice.finish_reason,
            transport_failures=failures)
