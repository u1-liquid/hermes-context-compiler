from contextlib import contextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import tempfile
import subprocess
import time


def component(value):
    return isinstance(value,str) and value not in ('','.','..') and value[0]!='-' and Path(value).name==value


def board_status(services, grant, *, active):
    board, task = grant['board'], grant['task']
    if not all(component(x) for x in (board,task,grant['tenant'],grant['agent'])) or grant['agent']!=services.profile:
        raise PermissionError('assignment')
    result = subprocess.run(['hermes','kanban','--board',board,'show',task,'--json'], capture_output=True,
                            timeout=4, text=True, check=True, stdin=subprocess.DEVNULL)
    data = parse(result.stdout)
    row = data['task']
    running = [r for r in data['runs'] if r['status']=='running']
    if (row['id'],row['tenant'],row['assignee']) != (task,grant['tenant'],services.profile):
        raise PermissionError('task mismatch')
    if active:
        if (services.process_role!='worker' or row['status']!='running' or len(running)!=1
                or running[0]['profile']!=services.profile or running[0]['ended_at'] is not None
                or str(running[0]['id'])!=os.environ.get('HERMES_KANBAN_RUN_ID')
                or board!=os.environ.get('HERMES_KANBAN_BOARD') or task!=os.environ.get('HERMES_KANBAN_TASK')):
            raise PermissionError('inactive assignment')
    elif running or row['status']!='done' or type(row['completed_at']) not in (float,int) or not row['completed_at']>0:
        raise PermissionError('not completed')
    return row


def publish(dest,data):
    if dest.resolve()!=dest:
        raise PermissionError('unsafe destination')
    dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, mode='w') as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.replace(tmp.name,dest)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def expired(s, *, apply=False):
    if s.settings.get('ov_enabled',False) is not False or s.process_role!='cli':
        return 0 if apply else {}
    grant = s.settings.get('assignment')
    now = time.time()
    paths = {}
    if grant:
        if grant['detail'] is not True:
            return 0 if apply else {}
        task = board_status(s,grant,active=False)
        age = (now-task['completed_at'])/86400
        if age < 14:
            return 0 if apply else {}
        root = Path(s.data_dir)/'tasks'/grant['board']/grant['task']
        store = Records(s,'prune')
        store.scope = json.dumps([s.profile,str(s.profile_home),str(store.root),grant['board'],grant['task'],grant['tenant']])
        state = root/'state.md'
        doc = parse(store.read(state,root))
        if not hmac.compare_digest(store.sign(doc['state']),doc['tag']):
            return 0 if apply else {}
        sessions = (root/s.profile).glob('*')
    else:
        sessions = (Path(s.data_dir)/'agents'/s.profile/'sessions').glob('*')
    for folder in sessions:
        if not component(folder.name) or folder.resolve()!=folder:
            continue
        if grant:
            stamp = (task['completed_at'],doc['tag'])
        else:
            store = Records(s,folder.name)
            chain = s.sessions.lineage(folder.name)
            if folder.name not in chain or any(x not in (s.settings.get('released_sessions') or []) for x in chain):
                continue
            entries = [s.sessions.get(x) for x in chain]
            if any(not r or not r.last_active or not r.ended_at for r in entries):
                continue
            stamp = tuple((r.session_id,r.last_active,r.ended_at,r.transcript_revision) for r in entries)
            if any(now-max(r.last_active,r.ended_at)<30*86400 for r in entries):
                continue
        for path in folder.glob('*.md'):
            meta = path.with_suffix('.json')
            data = parse(store.read(meta,folder))
            if data['session']!=folder.name or not hmac.compare_digest(store.sign(data),path.stem):
                continue
            if digest(store.read(path,folder))!=data['digest'] or not grant and now-path.stat().st_mtime<30*86400:
                continue
            paths[path,meta] = (stamp,path.stat(),meta.stat())
    if grant and age>=90 and not list((root/s.profile).glob('*/*.md')):
        paths[state,] = (task['completed_at'],doc['tag'],state.stat())
    if not apply:
        return paths

    removed = 0
    for group, expected in paths.items():
        if expired(s).get(group)!=expected:
            continue
        for path in group:
            path.unlink()
            removed += 1
    return removed


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate field')
    return result


def parse(data):
    return json.loads(data, object_pairs_hook=unique)


def numbered(value, start=1):
    row = parse(value) if isinstance(value, str) else value
    if row.get('truncated') or row.get('truncated_lines') or row.get('error'):
        raise ValueError('incomplete read')
    lines = row['content'].splitlines()
    if not all(line.startswith(f'{i}|') for i, line in enumerate(lines, start)):
        raise ValueError('range')
    return '\n'.join(line.partition('|')[2] for line in lines)


class Records:
    def __init__(self, services, session):
        self.services = services
        self.session = session
        self.base = Path(services.data_dir)
        self.root = Path(services.settings.get('root') or '.')
        self.scope = json.dumps([services.profile, str(services.profile_home), os.getuid(), session, str(self.root)])
        self.directory = self.base/'agents'/services.profile/'sessions'/session
        self.assignment = None
        self.origin = None
        self.cleanup = False

    def bind(self, ctx, event):
        s = self.services
        if ctx.session.session_id!=self.session or event.parent_session_id or ctx.session.in_delegated_child(include_subprocesses=True):
            raise PermissionError('session')
        if s.process_role=='worker':
            grant = s.settings.get('assignment')
            if not grant or ctx.session.kanban_task_id!=grant['task'] or not grant['detail'] is True:
                raise PermissionError('no task grant')
            self.assignment = grant
            self.directory = self.base/'tasks'/grant['board']/grant['task']/s.profile/self.session
            self.scope = json.dumps([s.profile,str(s.profile_home),str(self.root),grant['board'],grant['task'],grant['tenant']])
        elif ctx.session.kanban_task_id or os.environ.get('HERMES_KANBAN_TASK'):
            raise PermissionError('ambiguous assignment')
        elif s.process_role=='gateway':
            origin = ctx.session.origin
            if not origin or not origin.user_id or origin.user_id!=event.sender_id or not origin.chat_id or event.platform!=origin.platform:
                raise PermissionError('unknown sender')
            self.origin = [origin.platform,origin.chat_id,origin.thread_id,origin.user_id]
            self.scope = json.dumps([self.scope,self.origin])
            self.directory /= digest(self.scope)
        elif s.process_role!='cli' or event.platform!='cli' or ctx.session.origin:
            raise PermissionError('unsupported surface')
        self.key()

    def key(self):
        s = self.services
        if self.assignment:
            if s.settings.get('assignment')!=self.assignment:
                raise PermissionError('revoked')
            self.task = board_status(s,self.assignment,active=not self.cleanup)
        elif self.origin:
            if self.origin not in (s.settings.get('origins') or []):
                raise PermissionError('origin grant')
        elif s.process_role!='cli' or s.settings.get('single_user_cli') is not True:
            raise PermissionError('not a single user CLI')
        if (not self.session
                or not self.root.is_absolute() or self.root.resolve() != self.root or self.root == Path('/')
                or s.settings.get('root') != str(self.root) or not self.directory.is_relative_to(self.base)
                or any(Path(v).name != v or v in ('', '.', '..') for v in (s.profile, self.session))):
            raise PermissionError('no grant')
        key = s.secrets.get('MARKER_ISSUER_KEY')
        if not key or len(key) < 32:
            raise PermissionError('no trusted issuer')
        return key.encode()

    def read(self, path, root):
        if (not path.is_relative_to(root) or path.resolve(strict=True) != path
                or self.services.policy.check_read(str(path)) or not path.is_file()):
            raise PermissionError('not authorized')
        with path.open('rb') as stream:
            if os.fstat(stream.fileno()).st_size > 2000000:
                raise ValueError('not a complete tool read')
            return stream.read().decode()

    def sign(self, row):
        return hmac.digest(self.key(), json.dumps([self.scope, row], sort_keys=True).encode(), 'sha256').hex()

    def overview(self, client=None):
        self.key()
        if client is None:
            if not self.assignment:
                return {}
            root = self.directory.parents[1]
            path = root/'state.md'
            if not path.exists():
                return {}
            value = self.read(path,root)
        else:
            from openviking_sdk.client import NotFoundError
            try:
                value = client.read(self.prefix()+'/state.md')
            except NotFoundError:
                return {}
        doc = parse(value)
        if not hmac.compare_digest(self.sign(doc['state']),doc['tag']):
            raise PermissionError('unsigned overview')
        # Do not re-emit task prose copied by an earlier writer.
        return {k:v for k,v in doc['state'].items() if k in ('objects','updated','scope','observations')}

    def merge(self, facts, details, client=None):
        if not self.assignment and client is None:
            return
        info = self.overview(client)
        if self.assignment:
            info['scope'] = self.task['id']
        # The identity names a read, not a test target or a retry relationship.
        observation = facts['observation']
        group = digest(json.dumps(observation,sort_keys=True))
        status = dict(observation, suite=facts['Suite'],revision=facts['Revision'],
                      conditions=facts['Conditions'],linkage='unknown',
                      passed=facts.get('Passed',[]) if not facts['Failed'] else [],
                      unverified={case:dict(symptom=symptom,reference=details[case])
                                  for case,symptom in facts['Failed'].items()})
        observations = info.setdefault('observations',{})
        if observations.get(group)==status and (client is None or all(
                d['uri'] in info['objects'] for d in details.values())):
            return
        observations[group] = status
        if client is not None:
            info['updated'] = time.time()
            info.setdefault('objects',[]).extend(d['uri'] for d in details.values() if d['uri'] not in info['objects'])
        data = json.dumps(dict(state=info,tag=self.sign(info)))
        if len(data.encode())>32768:
            raise ValueError('overview too large')
        if client is not None:
            self.put(client,self.prefix()+'/state.md',data,'replace')
        else:
            state = self.directory.parents[1]/'state.md'
            publish(state,data)
            publish(self.base/'agents'/self.services.profile/'state.md',json.dumps({'assignment':str(state)}))

    def resume(self):
        if self.services.settings.get('ov_enabled',False) is not False:
            if not self.reader():
                return {}
            with self.connection() as client:
                info = self.overview(client)
                info = {k:v for k,v in info.items() if k not in ('objects','updated')}
        else:
            info = self.overview()
        if info and self.assignment:
            info['task_title'] = self.task['title']
        return info

    def issue(self, target, body, facts, call):
        self.key()
        original = self.read(Path(target), self.root)
        if original.removesuffix('\n') != body:
            raise ValueError('changed original')
        version = digest(original)
        directory = self.directory
        if directory.resolve() != directory:
            raise PermissionError('unsafe path')
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        details = {}
        for case, line in facts['Lines'].items():
            text = body.splitlines()[line - 1]
            record = dict(target=target, version=version, case=case, line=line, call=call, digest=digest(text),session=self.session)
            path = directory/(self.sign(record)+'.md')
            for dest, data in [(path.with_suffix('.json'), json.dumps(record)), (path, text)]:
                publish(dest,data)
                if self.read(dest, directory) != data:
                    raise ValueError('readback')
            details[case] = dict(path=str(path), offset=1, limit=1)
        self.merge(facts,details)
        for args in details.values():
            self.verify(args)
        return version, details

    def verify(self, args):
        if self.services.settings.get('ov_enabled', False) is not False:
            raise PermissionError('local store disabled')
        path = Path(args['path'])
        directory = self.directory
        self.key()
        if self.assignment:
            state = directory.parents[1]/'state.md'
            data = parse(self.read(state,directory.parents[1]))
            if not hmac.compare_digest(self.sign(data['state']), data['tag']) or not component(path.parent.name):
                raise PermissionError('overview')
            directory = directory.parent/path.parent.name
        if path.parent != directory or path.suffix != '.md' or args != dict(path=str(path), offset=1, limit=1):
            raise PermissionError('scope')
        row = parse(self.read(path.with_suffix('.json'), directory))
        if (self.assignment and row['session']!=directory.name) or not hmac.compare_digest(self.sign(row), path.stem):
            raise PermissionError('issuance')
        source = self.read(Path(row['target']), self.root)
        text = self.read(path, directory)
        if digest(source) != row['version'] or source.splitlines()[row['line']-1] != text or digest(text) != row['digest']:
            raise ValueError('stale')
        return text

    def reader(self):
        cfg = self.services.settings.get('ov') or {}
        if cfg.get('exclusive') is not True or list(cfg.get('reader_identity') or []) != [cfg[k] for k in ('url','account','user','actor')]:
            return None
        return cfg.get('reader') if cfg.get('reader') in ('openviking_read','mcp__openviking__read','mcp_openviking_read') else None

    def prefix(self):
        return 'viking://user/marker-'+self.sign(['ov',dict(self.services.settings.get('ov'))])

    @contextmanager
    def connection(self):
        from urllib.parse import urlsplit
        cfg = self.services.settings.get('ov') or {}
        token = self.services.secrets.get('MARKER_OV_KEY')
        url = urlsplit(cfg.get('url',''))
        if not token or url.scheme != 'https' or not url.hostname or url.username or url.path or url.query or url.fragment:
            raise PermissionError('no scoped endpoint')
        headers = {'x-api-key':token, 'x-openviking-account':cfg['account'], 'x-openviking-user':cfg['user'],
                   'x-openviking-actor-peer':cfg['actor'], 'x-gateway-token':''}
        if any(not value or value.strip()!=value for k,value in headers.items() if k!='x-gateway-token'):
            raise PermissionError('missing identity')
        async def authorize(request):
            self.key()
            if (str(request.url).split('/',3)[:3]!=cfg['url'].split('/') or
                    any(request.headers.get(k)!=v for k,v in headers.items()) or
                    any(k not in headers and k not in {'host','accept','accept-encoding','connection','user-agent','content-type','content-length'} for k in request.headers)):
                raise PermissionError('unexpected identity')

        try:
            from openviking_sdk import SyncHTTPClient
            client = SyncHTTPClient(url=cfg['url'], account=cfg['account'], user=cfg['user'], actor_peer_id=cfg['actor'],
                                    api_key=token, auth_mode='api_key', timeout=3, profile_enabled=False,
                                    extra_headers={'X-Gateway-Token':''}, event_hooks={'request':[authorize]})
            try:
                client.initialize()
                yield client
            finally:
                client.close()
        except Exception as exc:
            raise ValueError('remote unavailable: '+type(exc).__name__) from exc
    def put(self, client, uri, value, mode):
        client.write(uri,value,mode=mode,wait=False,options={'defer_processing':True})
        result = client.read(uri,with_meta=True)
        if result.content!=value:
            raise ValueError('remote readback')

    def remote(self, target, body, facts, call):
        original = self.read(Path(target), self.root)
        if original.removesuffix('\n') != body:
            raise ValueError('changed original')
        version = digest(original)
        details = {}
        with self.connection() as client:
            directory = self.prefix()
            from openviking_sdk.client import AlreadyExistsError
            try:
                client.mkdir(directory)
            except AlreadyExistsError:
                pass
            for case, line in facts['Lines'].items():
                text = body.splitlines()[line-1]
                doc = dict(text=text,digest=digest(text),line=line,target=target,version=version,case=case,call=call,session=self.session)
                uri = directory+'/'+self.sign(doc)+'.md'
                self.put(client,uri,json.dumps(doc),'create')
                details[case] = dict(uri=uri,raw=True)
            if not self.reader():
                raise PermissionError('no scoped reader')
            self.merge(facts,details,client)
        return version,details

    def checked(self,client,uri):
        value = client.read(uri)
        doc = parse(value)
        if uri!=self.prefix()+'/'+self.sign(doc)+'.md' or digest(doc['text'])!=doc['digest']:
            raise PermissionError('unissued')
        return value,doc

    def recover(self,args):
        uri = args['uri']
        if args!={'uri':uri,'raw':True} or args['raw'] is not True or not self.reader():
            raise PermissionError('range')
        with self.connection() as client:
            if uri not in self.overview(client)['objects']:
                raise PermissionError('foreign record')
            value,doc = self.checked(client,uri)
            source = self.read(Path(doc['target']),self.root)
            if digest(source)!=doc['version'] or source.splitlines()[doc['line']-1]!=doc['text']:
                raise ValueError('stale')
            return value


def remote_prune(s, apply):
    if s.process_role!='cli':
        raise PermissionError('CLI only')
    grant = s.settings.get('assignment')
    released = s.settings.get('released_sessions') or []
    candidates = []
    for session in (['prune'] if grant else released):
        store = Records(s,session)
        store.cleanup = True
        if not store.reader():
            raise PermissionError("unbound reader")
        if grant:
            if grant['detail'] is not True:
                raise PermissionError('no detail grant')
            store.assignment = grant
            store.scope = json.dumps([s.profile,str(s.profile_home),str(store.root),grant['board'],grant['task'],grant['tenant']])
        def age():
            store.key()
            if grant:
                return (time.time()-store.task['completed_at'])/86400
            chain = s.sessions.lineage(session)
            if session not in chain or not set(chain)<=set(s.settings.get('released_sessions') or []):
                return -1
            rows = [s.sessions.get(x) for x in chain]
            if any(not r or not r.last_active or not r.ended_at for r in rows):
                return -1
            return (time.time()-max(max(r.last_active,r.ended_at) for r in rows))/86400
        limit = 14 if grant else 30
        if age()<limit:
            continue
        with store.connection() as client:
            info = store.overview(client)
            if not info or not grant and time.time()-info['updated']<30*86400:
                continue
            state = store.prefix()+'/state.md'
            expected = set(info['objects']) | {state}
            page = client.ls_page(store.prefix(), offset=0, limit=100)
            if page['has_more'] or {row['uri'] for row in page['result']} != expected:
                raise PermissionError('incomplete inventory')
            def metadata(uri, value):
                stat = client.stat(uri)
                if stat['isDir'] is not False or stat['uri']!=uri or stat['size']!=len(value.encode()):
                    raise PermissionError('invalid metadata')
                return stat
            stamp = metadata(state,client.read(state))
            for uri in list(info['objects']):
                detail = metadata(uri,store.checked(client,uri)[0])
                candidates.append(uri)
                if apply:
                    if metadata(uri,store.checked(client,uri)[0])!=detail or store.overview(client)!=info or age()<limit:
                        raise PermissionError('changed')
                    client.rm(uri,recursive=False,wait=True)
                    info['objects'].remove(uri)
                    store.put(client,state,json.dumps(dict(state=info,tag=store.sign(info))),'replace')
                    stamp = metadata(state,client.read(state))
            if age()>=(90 if grant else 30):
                candidates.append(state)
                if apply and not info['objects'] and metadata(state,client.read(state))==stamp and store.overview(client)==info and age()>=(90 if grant else 30):
                    client.rm(state,recursive=False,wait=True)
    return ('Removed: ' if apply else 'Preview: ')+str(candidates)
