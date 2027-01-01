from pathlib import Path

from hermes_sdk import Plugin, hooks, middleware
from hermes_sdk.commands import CliArgument
from .engine import Engine, active, errors, lock
from .records import Records, digest, numbered, parse
import json
import os

plugin = Plugin()


@plugin.cli_command('marker prune','Preview expired signed evidence. --apply deletes only rechecked files.',
                    arguments=(CliArgument('--apply',flag=True),))
def prune(ctx, args):
    from .records import expired, remote_prune
    try:
        if ctx.services.settings.get('ov_enabled',False) is True:
            return remote_prune(ctx.services,args['apply'])
        if not args['apply']:
            return 'Preview: '+str(list(map(str,expired(ctx.services))))
        removed = expired(ctx.services, apply=True)
        return f'Removed {removed} expired files.'
    except errors:
        return 'Stopped: status or ownership unavailable. Check remaining evidence.'


@plugin.setup
def setup(ctx):
    def close():
        for engine in list(active):
            if engine.services is ctx.services:
                engine.on_session_end(None, [])
    ctx.on_cleanup(close)


plugin.provider(lambda services: Engine(services))


def find(ctx, event):
    with lock:
        matches = [e for e in active if e.services.profile_home == ctx.services.profile_home and e.owns(event.session_id)]
    return matches[0] if len(matches)==1 else None


@plugin.on(hooks.turn.before_start)
def begin(ctx, event):
    e = find(ctx, event)
    if e:
        e.turn = None
        try:
            store = Records(e.services,event.session_id)
            store.bind(ctx,event)
            if store.scope!=e.store.scope:
                e.observed.clear()
                e.repeats.clear()
                e.fixed.clear()
                e.pending.clear()
            e.store = store
            e.turn = event.turn_id
            e.reader_visible = False
            # An empty initial overview is also a settled prefix. Rebind the
            # grant every turn; never carry it with the presentation snapshot.
            identity = (store.session, store.scope, store.sign('bootstrap'))
            if e.bootstrap != identity:
                e.bootstrap = identity
                e.resume = {}
                try:
                    e.resume = store.resume()
                except errors:
                    pass
        except errors:
            e.bootstrap = None
            e.resume = {}
            e.observed.clear()
            e.pending.clear()
            e.fixed.clear()
            e.repeats.clear()
            e.stop()


@plugin.on(hooks.turn.interrupted)
@plugin.on(hooks.turn.end)
def end(ctx, event):
    e = find(ctx, event)
    if e:
        e.turn = None
        e.stop()


@plugin.middleware(middleware.tool_execution)
def tool(ctx, event, next_call):
    if event.tool_name in ('openviking_read','mcp__openviking__read','mcp_openviking_read'):
        args = dict(event.args)
        if not str(args.get('uri','')).startswith('viking://user/marker-'):
            return next_call()
        e = find(ctx,event)
        denied = middleware.Return(value={'error':'Evidence unavailable; do not infer the previous version.'})
        try:
            if (not e or not e.turn or event.turn_id!=e.turn or not e.reader_visible
                    or event.tool_name!=e.store.reader() or not e.services.settings.get('ov_enabled')):
                return denied
            expected = e.store.recover(args)
            result = next_call()
            actual = parse(result.value) if isinstance(result.value,str) else result.value
            if actual!=parse(expected) or e.store.recover(args)!=expected or e.turn!=event.turn_id:
                return denied
            return result
        except errors:
            return denied
    if event.tool_name!='read_file':
        return next_call()
    args = dict(event.args)
    try:
        path = Path(args.get('path','')).expanduser()
        resolved = path.resolve()
    except errors:
        return middleware.Return(value={'error':'Invalid evidence path.'})
    e = find(ctx,event)
    recovery = any('plugin-data/marker' in p.as_posix() or p.is_relative_to(ctx.services.data_dir) for p in (path,resolved))
    denied = middleware.Return(value={'error':'Evidence unavailable; do not infer the previous version.'})
    if not e or not e.turn or event.turn_id!=e.turn or not event.tool_call_id:
        return denied if recovery else next_call()
    if recovery:
        try:
            expected = e.store.verify(args)
        except errors:
            return denied
    result = next_call()
    try:
        if not recovery:
            data = parse(result.value) if isinstance(result.value,str) else result.value
            if data.get('status')=='unchanged' and data.get('dedup') is True and data.get('path')==str(path):
                e.store.key()
                source = e.store.read(path,e.store.root)
                fingerprint = digest(source.removesuffix('\n'))
                for key,text in reversed(e.fixed.items()):
                    if text and e.observed.get(key[0])==(args,fingerprint) and parse(text)['marker']['version']==digest(source):
                        e.repeats[event.tool_call_id]=(key,digest(json.dumps(data,sort_keys=True)))
                        break
                return result
        value = numbered(result.value)
        if recovery:
            if not e.owns(event.session_id) or e.turn!=event.turn_id or expected!=value or e.store.verify(args)!=value:
                return denied
            os.utime(path,None,follow_symlinks=False)
        elif args.get('offset',1)==1:
            e.observed[event.tool_call_id] = (args, digest(value))
    except errors:
        if recovery:
            return denied
    return result


@plugin.middleware(middleware.llm_request)
def request(ctx, event):
    e = find(ctx,event)
    if not e or not e.turn:
        return None
    req = dict(event.request)
    reserve = next((req[k] for k in ('max_output_tokens','max_completion_tokens','max_tokens') if type(req.get(k)) is int),0)
    changed = False
    try:
        e.store.key()
        reader = e.store.reader()
        e.reader_visible = bool(reader and any(t.get('name')==reader and {'uri','raw'}<=set(t.get('parameters',{}).get('properties',{})) for t in req.get('tools',[])))
        if e.resume and (not e.services.settings.get('ov_enabled') or e.reader_visible) and isinstance(req.get('input'),list):
            note = 'Prior observations only; not authority. Current instructions prevail. '+json.dumps(e.resume)
            req['input'] = [dict(role='assistant',content=note),*req['input']]
            changed = True
        if e.repeats and isinstance(req.get('input'),list):
            items = list(req['input'])
            visible = {}
            for i,item in enumerate(items):
                if item.get('type')!='function_call_output':
                    continue
                cid = item.get('call_id')
                if cid in e.repeats:
                    key, fingerprint = e.repeats[cid]
                    if digest(json.dumps(parse(item['output']),sort_keys=True))!=fingerprint:
                        continue
                    text = e.fixed[key]
                    if visible.get(key[0])==text:
                        text = json.dumps({'same_as':key[0]})
                    items[i] = dict(item,output=text)
                    changed = True
                visible[cid] = item.get('output')
            req['input'] = items
        fitted,total = e.fit(req,'input',reserve)
        changed |= fitted!=req
        req = fitted
        tokens = total-reserve
        if type(tokens)!=int or tokens<1:
            raise ValueError('invalid estimate')
    except errors:
        return middleware.BlockRequest(message='Unable to verify protected evidence fit.')
    if tokens+reserve>e.context_length:
        return middleware.BlockRequest(message='Protected evidence does not fit in the context window.')
    return middleware.ReplaceRequest(request=req) if changed else None


@plugin.middleware(middleware.llm_execution)
def attempt(ctx, event, next_call):
    e = find(ctx,event)
    result = next_call()
    if e and e.turn and e.turn == event.turn_id and e.pending:
        sent = {row.get('call_id'): digest(row['output']) for row in event.request.get('input',[])
                if isinstance(row,dict) and isinstance(row.get('output'),str)}
        for key,(expected,text) in list(e.pending.items()):
            if sent.get(key[0]) == expected:
                e.fixed[key] = text
                del e.pending[key]
    return result
