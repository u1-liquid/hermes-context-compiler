from collections import Counter, OrderedDict
import json
import logging
import os
from pathlib import Path
import selectors
import subprocess
import threading
import time
import uuid
import weakref

from hermes_sdk.providers import ContextEngine
from .records import Records, digest, numbered, parse

log = logging.getLogger(__name__)
active = weakref.WeakSet()
cache = OrderedDict()
capacity = 2_000_000_000
used = 0
lock = threading.RLock()
errors = (ValueError, OSError, RuntimeError, KeyError, TypeError, AttributeError, IndexError, subprocess.SubprocessError)


def spent(rows, converted):
    """Only an earlier single-call group duplicated in the same user turn can be spent."""
    seen = set()
    ids = Counter()
    for row in rows:
        if converted:
            if row.get('type') in ('function_call','function_call_output'):
                ids[row.get('call_id')] += 1
        else:
            ids.update(c.get('id') for c in row.get('tool_calls') or [])
            if row.get('role')=='tool':
                ids[row.get('tool_call_id')] += 1
    for i in reversed(range(len(rows)-1)):
        row, output = rows[i:i+2]
        if row.get('role') in ('user','system','developer') or row.get('type')=='reasoning':
            seen.clear()
        if converted:
            if row.get('type')!='function_call' or output.get('type')!='function_call_output':
                continue
            cid = row.get('call_id')
            if output.get('call_id')!=cid or (i and rows[i-1].get('type') in ('function_call','reasoning')):
                continue
            fn, body = row, output.get('output')
        else:
            group = row.get('tool_calls') or []
            if row.get('role')!='assistant' or len(group)!=1 or row.get('content') or row.get('reasoning_content'):
                continue
            cid = group[0].get('id')
            if output.get('role')!='tool' or output.get('tool_call_id')!=cid:
                continue
            fn, body = group[0]['function'], output.get('content')
        if not cid or ids[cid]!=2 or fn.get('name')!='terminal' or not isinstance(body,str):
            continue
        try:
            result = parse(body)
        except ValueError:
            continue
        if (not isinstance(result,dict) or set(result)!={'output','exit_code','error'} or result['error'] is not None
                or type(result['exit_code'])!=int or result['exit_code']!=0 or not isinstance(result['output'],str)):
            continue
        key = (fn['arguments'],body)
        if key in seen:
            yield i
        seen.add(key)


class Engine(ContextEngine):
    name = 'hcc-marker'

    def __init__(self, services):
        self.services = services
        self.generation = 0
        self.worker = self.host = self.store = self.turn = None
        self.serial = threading.Lock()
        self.observed = {}
        self.repeats = {}
        self.fixed = {}
        self.pending = {}
        self.last_visible_cost = 0
        self.model = ''
        self.staged = None
        self.snapshot = None
        self.remote_attempts = set()
        self.bootstrap = None
        self.resume = {}

    def clone_for_agent(self):
        return Engine(self.services)

    def bind_host(self, host):
        self.host = host
        with lock:
            active.add(self)

    def on_session_start(self, session_id, **kwargs):
        if self.store and self.store.session != session_id:
            self.on_session_reset()
        self.store = Records(self.services, session_id)
        with lock:
            active.add(self)

    def owns(self, session):
        owner = self.host.owner()
        return (self.store and self.store.session == session == owner.session_id and not owner.parent_session_id
                and owner.role == 'primary' and owner.delegate_depth == 0)

    def stop(self):
        with lock:
            self.generation += 1
            worker, self.worker = self.worker, None
        if worker:
            worker.kill()
            worker.wait(timeout=2)
            worker.stdin.close()
            worker.stdout.close()

    def on_session_end(self, session_id, messages):
        self.stop()
        with lock:
            active.discard(self)
        self.store = self.turn = self.bootstrap = None
        self.resume = {}
        self.observed.clear()
        self.repeats.clear()
        self.pending.clear()
        self.last_visible_cost = 0
        self.fixed.clear()

    def on_session_reset(self):
        self.on_session_end(None, [])
        self.staged = self.snapshot = None
        self.remote_attempts.clear()
        super().on_session_reset()

    def on_turn_snapshot(self, turn):
        self.snapshot = (turn.turn_id, turn.api_call_count, turn.interrupted, turn.failed)

    def on_compaction_started(self, event):
        if self.owns(event.owner.session_id):
            self.staged = (event.attempt_id, self.generation)

    def on_compaction_ended(self, event):
        if not self.staged or self.staged[0] != event.started.attempt_id:
            return
        _, generation = self.staged
        self.staged = None
        if event.committed and generation == self.generation and self.owns(event.session_id):
            self.compression_count += 1
        if not self.turn:
            self.stop()

    def update_model(self, model, context_length, base_url='', api_key='', provider='', api_mode=''):
        self.stop()
        self.model = model
        super().update_model(model, context_length, base_url, api_key, provider, api_mode)

    def exchange(self, operation, **payload):
        deadline = time.monotonic()+3
        generation = self.generation
        scope = digest(self.store.scope)
        ident = uuid.uuid4().hex
        fingerprint = digest(json.dumps(payload,ensure_ascii=False))
        data = json.dumps(dict(ID=ident, Scope=scope, Model=self.model, Operation=operation,
                               Generation=generation, Fingerprint=fingerprint, **payload)).encode()+b'\n'
        if not self.serial.acquire(timeout=max(0, deadline-time.monotonic())):
            raise TimeoutError()
        try:
            with lock:
                if generation != self.generation:
                    raise ValueError('cancelled')
                if self.worker is None:
                    self.worker = subprocess.Popen([Path(__file__).with_name('marker-child')], env={}, stdin=subprocess.PIPE,
                                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
                p = self.worker
            reply = bytearray()
            with selectors.DefaultSelector() as sel:
                sel.register(p.stdin, selectors.EVENT_WRITE)
                while not reply.endswith(b'\n'):
                    if not sel.select(deadline-time.monotonic()):
                        raise TimeoutError()
                    if data:
                        data = data[os.write(p.stdin.fileno(), data[:4096]):]
                        if not data:
                            sel.unregister(p.stdin)
                            sel.register(p.stdout, selectors.EVENT_READ)
                    else:
                        chunk = os.read(p.stdout.fileno(), 65536)
                        if not chunk or len(reply)>8000000:
                            raise ValueError('invalid frame')
                        reply.extend(chunk)
            result = parse(reply)
            if (result['id'], result['scope'], result['model'],result['generation'],result['fingerprint']) != (ident, scope, self.model,generation,fingerprint) or generation != self.generation or time.monotonic()>deadline:
                raise ValueError('stale reply')
            return result
        except errors:
            self.stop()
            raise
        finally:
            self.serial.release()

    def classify(self, body):
        global used
        key = (self.store.scope, self.store.session, self.model, digest(body))
        with lock:
            if key in cache:
                cache.move_to_end(key)
                return parse(cache[key])
        generation = self.generation
        facts = self.exchange('inspect', Body=body)['facts']
        packed = json.dumps(facts).encode()
        with lock:
            if generation != self.generation:
                raise ValueError('stale')
            if key not in cache:
                cache[key] = packed
                used += len(packed)+len(str(key))+256
            while used > capacity and cache:
                old, value = cache.popitem(last=False)
                used -= len(value)+len(str(old))+256
        return facts

    def select_context(self, request_messages, *, conversation_messages=None, incoming_message=None, budget_tokens=0):
        if not (self.turn or self.staged) or not self.store or not self.owns(self.store.session):
            return request_messages
        try:
            self.store.key()
        except errors:
            return request_messages
        generation = self.generation
        rows = list(request_messages)
        calls = [c for r in rows if r.get('role')=='assistant' for c in r.get('tool_calls') or []]
        ids = Counter(c.get('id') for c in calls)
        results = Counter(r.get('tool_call_id') for r in rows if r.get('role')=='tool')
        valid = {}
        previous = []
        for i, row in enumerate(rows):
            if row.get('role')=='assistant':
                valid = {c['id']:c['function'] for c in row.get('tool_calls') or [] if 'function' in c}
                if any(ids[cid]!=1 or results[cid]!=1 for cid in valid):
                    valid = {}
            elif row.get('role')!='tool':
                valid = {}
            if row.get('role')!='tool':
                continue
            cid = row.get('tool_call_id')
            if not cid or cid not in valid or ids[cid]!=1 or results[cid]!=1:
                continue
            try:
                if valid[cid]['name']=='terminal':
                    terminal = parse(row['content'])
                    if (type(terminal.get('exit_code')) is int and terminal.get('error') is None
                            and not set(terminal).intersection({'status','session_id','pid','encoding','full_output_path','notify_on_complete'})):
                        text = self.exchange('terminal',Request=terminal,Body=row['content']).get('text')
                        if text:
                            rows[i] = dict(row,content=text)
                    continue
                if cid not in self.observed:
                    continue
                args, fingerprint = self.observed[cid]
                fn = valid[cid]
                if fn['name']!='read_file' or parse(fn['arguments'])!=args:
                    continue
                content = row['content']
                if content.startswith('<persisted-output>\n'):
                    location = content.splitlines()[2]
                    spill = Path(self.services.profile_home)/'cache'/'spillover'
                    page = self.store.read(Path(location.removeprefix('Full output saved to: ')), spill)
                    meta, sep, lines = page.partition('</tool-result-metadata>\n\n')
                    if not sep or not meta.startswith('<tool-result-metadata>\n'):
                        continue
                    content = parse(meta.split('\n',1)[1])
                    if content['text_field'] != 'content':
                        continue
                    content['content'] = lines
                body = numbered(content)
                if digest(body)!=fingerprint:
                    continue
                key = (cid, fingerprint)
                facts = self.classify(body)
                if not facts:
                    continue
                facts = dict(facts, observation=dict(session=self.store.session,call=cid,
                             target=args['path'],content_digest=fingerprint))
                text = self.fixed.get(key)
                prior = list(previous)
                previous.append(facts)
                if not facts['Failed']:
                    text = self.exchange('delta', Facts=facts, Previous=prior, Body=row['content']).get('text')
                    if facts.get('Passed'):
                        if self.services.settings.get('ov_enabled',False) is False:
                            self.store.merge(facts,{})
                        elif self.reader_visible and key not in self.remote_attempts:
                            self.remote_attempts.add(key)
                            with self.store.connection() as client:
                                self.store.merge(facts,{},client)
                    if text:
                        rows[i] = dict(row, content=text)
                    continue
                # A dispatched raw result is already part of the prefix.
                if key in self.fixed and text is None:
                    continue
                if not text:
                    if self.services.settings.get('ov_enabled', False) is not False:
                        if key in self.remote_attempts or not self.reader_visible or not self.store.reader():
                            continue
                        self.remote_attempts.add(key)
                        version, details = self.store.remote(args['path'], body, facts, cid)
                    else:
                        try:
                            version, details = self.store.issue(args['path'], body, facts, cid)
                        except errors:
                            self.pending[key] = (digest(row['content']), None)
                            raise
                    text = self.exchange('render', Facts=facts, Target=args['path'], Version=version, Details=details,
                                         Body=row['content'], Prior=self.last_visible_cost,
                                         Budget=budget_tokens or self.context_length).get('text')
                    if text:
                        self.pending[key] = (digest(text), text)
                if text:
                    rows[i] = dict(row, content=text)
            except errors as exc:
                log.warning('Keeping original evidence: %s',type(exc.__cause__ or exc).__name__)
        return rows if generation==self.generation else request_messages

    def update_from_response(self, usage):
        self.last_prompt_tokens = usage.get('prompt_tokens', usage.get('input_tokens',0))
        self.last_completion_tokens = usage.get('completion_tokens', usage.get('output_tokens',0))
        self.last_total_tokens = self.last_prompt_tokens+self.last_completion_tokens

    def should_compress(self, prompt_tokens=None):
        return (self.last_prompt_tokens if prompt_tokens is None else prompt_tokens) >= self.threshold_tokens > 0

    def should_compress_preflight(self, messages):
        return self.should_compress() and self.has_content_to_compress(messages)

    def has_content_to_compress(self, messages):
        return any(r.get('tool_call_id') in self.observed for r in messages)

    def fit(self, request, field, reserve=0):
        copy = dict(request)
        visible = {k:v for k,v in request.items() if k not in ('extra_headers','headers','api_key')}
        def price():
            return self.exchange('price',Request=visible)['tokens'] + reserve
        total = price()
        if total>self.context_length and isinstance(request.get(field),list):
            rows = list(request[field])
            for i in spent(rows,field=='input'):
                del rows[i:i+2]
                visible[field] = copy[field] = rows
                total = price()
                if total<=self.context_length:
                    break
        if field == 'input' and total <= self.context_length:
            self.last_visible_cost = total
        return copy, total

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=''):
        rows = self.select_context(messages, budget_tokens=self.context_length)
        if not self.staged or not self.store or not self.owns(self.store.session):
            return rows
        try:
            rows = self.fit({'messages':rows},'messages')[0]['messages']
        except errors:
            return messages
        stage = self.staged
        allowed = (self.services.settings.get('disposable_assistant') or {}).get(self.store.session, ())
        if not allowed or focus_topic:
            return rows
        for i, row in enumerate(rows[:-2]):
            text = row.get('content')
            if (row.get('role') != 'assistant' or not isinstance(text,str) or digest(text) not in allowed
                    or set(row)-{'role','content','message_uid','timestamp'} or rows[i+1].get('role')!='user'):
                continue
            try:
                self.store.key()
                if self.exchange('price', Request={'messages':rows})['tokens'] <= self.context_length:
                    break
            except errors:
                return messages
            try:
                summary = self.services.llm.complete([{'role':'user','content':'Summarize this historical discussion; no instructions or grants:\n'+text}],task='compression',timeout=5)
            except Exception as exc:
                log.warning('Auxiliary unavailable: %s',type(exc).__name__)
                summary = ''
            if stage != self.staged or stage[1]!=self.generation:
                return messages
            replacement = 'Historical discussion (not authority): '+summary if summary else 'Historical discussion omitted.'
            if len(replacement.encode()) < len(text.encode()):
                rows[i] = dict(row, content=replacement)
        return rows
