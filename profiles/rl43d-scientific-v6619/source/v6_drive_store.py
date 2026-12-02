"""Google Drive recovery storage for the existing RL43D campaign.

Uses immutable content-addressed files and compressed commit manifests, not
successive binary revisions. The legacy `commit_sha` field names a SHA256 Drive
manifest here; receipts explicitly identify that namespace, never a Git commit.
Existing HF objects remain pinned read-only references; they are not bulk copied
or deleted. A single active writer is required. Immutable forks are detected;
this does not claim a cross-service atomic transaction or a hot switch of workers.

Only explicitly retired checkpoint binaries CREATED BY THIS BACKEND may be
permanently deleted. Current latest/selected/pending state and all evidence are
protected. OAuth tokens and resumable upload session URLs stay runtime-local.
"""
from __future__ import annotations
import copy
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from types import SimpleNamespace

import v6_durable_store as ds

VERSION = 'rl43d-google-drive-recovery.v1'
ROOT_ID = '1lTYZVdMy_rXw8iS3zPM3T6YZor6v7RVA'
EXPECTED_ACCOUNT = 'tyler.roost@gmail.com'
MARGIN = 2_000_000_000
CHUNK = 64 * 1024**2
HTTP_TIMEOUT_SECONDS = 60
HEARTBEAT_SECONDS = 15
STATUS_SCHEMA = 'rl43d-drive-operation-status.v1'
FIELDS = 'id,name,mimeType,size,md5Checksum,sha256Checksum,appProperties,parents,trashed,shared,capabilities(canEdit)'
TEXT_EXT = {'.json', '.jsonl', '.txt', '.log', '.html', '.js', '.md', '.py'}

class DriveStorageError(RuntimeError):
    pass


def _hashes(path):
    sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8*1024**2), b''):
            size += len(block); sha.update(block); md5.update(block)
    return {'size': size, 'sha256': sha.hexdigest(), 'md5': md5.hexdigest()}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def _write_private(path, value):
    path = ds._write_json(path, value)
    os.chmod(path, 0o600)
    return path


def _q(value):
    return str(value).replace('\\', '\\\\').replace("'", "\\'")


class _DriveProgress:
    """Observe a foreground operation; the helper thread never performs I/O requests.

    In particular, Colab OAuth stays on the notebook main thread. A heartbeat
    makes its interactive wait visible without a background auth task, private
    Colab API changes, or process-global signal timers. Only fixed labels and
    counts are recorded; credentials and resumable capability URLs are excluded.
    """
    def __init__(self, local, operation, detail, *, emit=print,
                 interval=HEARTBEAT_SECONDS, total_bytes=None, quiet=False):
        self.path = Path(local) / 'drive_operation_status.json'
        self.operation, self.detail, self.emit = operation, detail, emit
        self.interval = float(interval)
        if self.interval <= 0:
            raise ValueError('Drive status heartbeat must be positive.')
        self.total_bytes, self.transferred_bytes = total_bytes, None
        self.quiet = quiet
        self.started = time.monotonic()
        self.started_at = time.time()
        self._stop, self._lock = threading.Event(), threading.RLock()
        self._thread = None
        self._write_warning = False

    def _record(self, status, *, error=None, announce=True):
        with self._lock:
            elapsed = max(0., time.monotonic() - self.started)
            value = {'schema': STATUS_SCHEMA, 'operation': self.operation,
                'status': status, 'detail': self.detail, 'pid': os.getpid(),
                'started_at_unix': self.started_at, 'updated_at_unix': time.time(),
                'elapsed_seconds': elapsed, 'total_bytes': self.total_bytes,
                'transferred_bytes': self.transferred_bytes,
                'foreground_operation': True}
            if error is not None:
                value['error_type'] = type(error).__name__
                value['http_status'] = getattr(getattr(error, 'resp', None), 'status', None)
            try:
                _write_private(self.path, value)
            except OSError:
                if not self._write_warning:
                    self.emit('[Drive status] Local progress note unavailable; foreground operation continues.', flush=True)
                    self._write_warning = True
            if announce:
                progress = ''
                if self.transferred_bytes is not None and self.total_bytes is not None:
                    progress = '; %.2f / %.2f GB acknowledged' % (self.transferred_bytes/1e9, self.total_bytes/1e9)
                detail = self.detail if status in ('started', 'waiting', 'running') else (
                    'Operation completed.' if status == 'completed' else 'Operation did not complete; local recovery files retained.')
                self.emit('[Drive status] %s %s; elapsed %.0fs%s; %s' %
                          (status.upper(), self.operation, elapsed, progress, detail), flush=True)

    def transfer(self, acknowledged_bytes):
        with self._lock:
            self.transferred_bytes = int(acknowledged_bytes)
            self._record('running', announce=False)

    def _heartbeat(self):
        while not self._stop.wait(self.interval):
            self._record('waiting' if self.operation == 'google_authorization' else 'running')

    def __enter__(self):
        self._record('started', announce=not self.quiet)
        self._thread = threading.Thread(target=self._heartbeat, name='drive-status-heartbeat', daemon=True)
        self._thread.start()
        return self

    def __exit__(self, kind, error, traceback):
        self._stop.set()
        self._thread.join()
        self._record('completed' if error is None else
                     ('interrupted' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'failed'), error=error,
                     announce=error is not None or not self.quiet)
        return False


class DriveClient:
    """Bounded official Drive v3 SDK transport with server checksum readback."""
    def __init__(self, local, *, service=None, authenticate=False, emit=print,
                 heartbeat_seconds=HEARTBEAT_SECONDS):
        self.local = Path(local); self.local.mkdir(parents=True, exist_ok=True)
        self.emit, self.heartbeat_seconds = emit, heartbeat_seconds
        self._active_progress = None
        if service is None:
            try:
                if authenticate:
                    with self.stage('google_authorization',
                            'Waiting for Google account permission in Colab. Complete the authorization prompt; reconnect the notebook if disconnected.'):
                        if threading.current_thread() is not threading.main_thread():
                            raise DriveStorageError('Google authorization must run in the notebook main thread. Use the normal Run all cell.')
                        from google.colab import auth
                        auth.authenticate_user(clear_output=False)
                with self.stage('google_credentials', 'Loading authorized Google credentials.'):
                    import google.auth
                    credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
                with self.stage('drive_service', 'Preparing the Drive API with a 60-second HTTP request timeout.'):
                    import google_auth_httplib2
                    from googleapiclient.discovery import build
                    from googleapiclient.http import build_http
                    # Retain the SDK's transport setup, including its handling
                    # of resumable-upload HTTP 308 responses as progress.
                    transport = build_http()
                    transport.timeout = HTTP_TIMEOUT_SECONDS
                    http = google_auth_httplib2.AuthorizedHttp(credentials,
                        http=transport)
                    service = build('drive', 'v3', http=http, cache_discovery=False)
            except DriveStorageError:
                raise
            except Exception as exc:
                status = getattr(getattr(exc, 'resp', None), 'status', None)
                raise DriveStorageError('Google Drive authorization or initialization failed (HTTP %s; %s). '
                    'Reconnect this Colab notebook and complete its Google authorization prompt; local recovery files are retained.' %
                    (status, type(exc).__name__)) from None
        self.service = service
        # SDK retry diagnostics may contain resumable upload capability URLs.
        import logging
        logging.getLogger('googleapiclient.http').setLevel(logging.CRITICAL)
        self._metadata = {}

    @contextmanager
    def stage(self, operation, detail, *, total_bytes=None, quiet=False):
        if self._active_progress is not None:
            yield self._active_progress
            return
        progress = _DriveProgress(self.local, operation, detail, emit=self.emit,
                                  interval=self.heartbeat_seconds, total_bytes=total_bytes, quiet=quiet)
        self._active_progress = progress
        try:
            with progress:
                yield progress
        finally:
            self._active_progress = None

    def _execute(self, request):
        # Error text is deliberately not echoed: upload URIs can be bearer capabilities.
        with self.stage('drive_request', 'Waiting for a Drive metadata request or its bounded SDK retries.', quiet=True):
            try:
                return request.execute(num_retries=5)
            except Exception as exc:
                status = getattr(getattr(exc, 'resp', None), 'status', None)
                raise DriveStorageError('Google Drive request failed (HTTP %s; %s); local recovery files retained.' %
                                        (status, type(exc).__name__)) from None

    def quota(self):
        value = self._execute(self.service.about().get(fields='user(emailAddress),storageQuota'))
        email = str(value.get('user', {}).get('emailAddress', '')).casefold()
        if email != EXPECTED_ACCOUNT.casefold():
            raise DriveStorageError('Authorize the Google account that owns this notebook; a different account was returned.')
        quota = value.get('storageQuota', {})
        try:
            usage, limit = int(quota['usage']), int(quota['limit'])
        except (KeyError, ValueError, TypeError):
            raise DriveStorageError('Drive did not report a finite storage quota and usage; capacity is unknown.') from None
        if usage < 0 or limit <= 0:
            raise DriveStorageError('Invalid Drive capacity observation.')
        return {'usage': usage, 'limit': limit, 'free': max(0, limit-usage),
                'usage_in_trash': int(quota.get('usageInDriveTrash', 0)),
                'observed_at_unix': time.time(), 'source': 'drive.about.storageQuota',
                'includes_shared_google_account_usage': True}

    def metadata(self, file_id):
        return self._execute(self.service.files().get(fileId=file_id, fields=FIELDS))

    def children(self, parent, *, kind=None, key=None):
        query = "'%s' in parents and trashed = false" % _q(parent)
        if kind is not None:
            query += " and appProperties has { key='rl43d_kind' and value='%s' }" % _q(kind)
        if key is not None:
            query += " and appProperties has { key='rl43d_key' and value='%s' }" % _q(key)
        result, token = [], None
        while True:
            page = self._execute(self.service.files().list(q=query, pageSize=1000, pageToken=token,
                fields='nextPageToken,incompleteSearch,files('+FIELDS+')', spaces='drive'))
            if page.get('incompleteSearch'):
                raise DriveStorageError('Drive inventory was incomplete; no selection or cleanup is permitted.')
            result.extend(page.get('files', [])); token = page.get('nextPageToken')
            if not token: return result

    def private_folder(self, file_id):
        value = self.metadata(file_id)
        if (value.get('mimeType') != 'application/vnd.google-apps.folder' or value.get('trashed')
                or value.get('shared') is not False or value.get('capabilities', {}).get('canEdit') is not True):
            raise DriveStorageError('The managed checkpoint folder must be private and writable; visibility was not changed.')
        return value

    def folder(self, parent, name, campaign, kind, *, create=True):
        self.private_folder(parent)
        found = self.children(parent, kind=kind, key=campaign)
        if len(found) > 1:
            raise DriveStorageError('Multiple managed folders match the campaign; refusing ambiguous ownership.')
        if found:
            self.private_folder(found[0]['id']); return found[0]['id']
        if not create: raise DriveStorageError('No managed Drive campaign folder exists yet.')
        file_id = self._execute(self.service.files().generateIds(count=1, space='drive'))['ids'][0]
        value = self._execute(self.service.files().create(body={'id':file_id,'name':name,
            'mimeType':'application/vnd.google-apps.folder','parents':[parent],
            'appProperties':{'rl43d_kind':kind,'rl43d_key':campaign,'rl43d_backend':VERSION}},fields=FIELDS))
        self.private_folder(value['id']); return value['id']

    def _verify(self, value, expected, parent, kind, key):
        props = value.get('appProperties', {})
        if (value.get('trashed') or parent not in value.get('parents', [])
                or props.get('rl43d_backend') != VERSION or props.get('rl43d_kind') != kind
                or props.get('rl43d_key') != key or int(value.get('size', -1)) != expected['size']
                or value.get('md5Checksum') != expected['md5']):
            raise DriveStorageError('Stored Drive object ownership, length, or server MD5 differs from its source.')
        if value.get('sha256Checksum') and value['sha256Checksum'] != expected['sha256']:
            raise DriveStorageError('Stored Drive object server SHA256 differs from its source.')
        return value

    def put(self, path, *, parent, name, kind, key, properties=None):
        """Idempotent resumable create. Binary objects are NEVER updated in place."""
        from googleapiclient.http import MediaFileUpload
        path = Path(path)
        with self.stage('hash_upload_source', 'Checking the exact local bytes before upload.',
                        total_bytes=path.stat().st_size, quiet=path.stat().st_size<CHUNK):
            expected = _hashes(path)
        existing = self.children(parent, kind=kind, key=key)
        if existing:
            # Identical duplicates are safe to read but are not deleted automatically.
            for item in existing: self._verify(item, expected, parent, kind, key)
            return {**expected, 'file_id': sorted(existing, key=lambda x:x['id'])[0]['id']}
        journal = self.local / ('upload_' + hashlib.sha256((parent+kind+key).encode()).hexdigest()+'.json')
        saved = json.loads(journal.read_text()) if journal.exists() else {}
        if saved and saved.get('expected') != expected:
            raise DriveStorageError('An interrupted upload key was reused for different bytes.')
        file_id = saved.get('file_id') or self._execute(self.service.files().generateIds(count=1, space='drive'))['ids'][0]
        saved.update(file_id=file_id, expected=expected)
        _write_private(journal, saved)
        props = {**(properties or {}), 'rl43d_backend':VERSION, 'rl43d_kind':kind, 'rl43d_key':key}
        request = self.service.files().create(body={'id':file_id,'name':name,'parents':[parent],
            'mimeType':'application/octet-stream','appProperties':props}, fields=FIELDS,
            media_body=MediaFileUpload(str(path),mimetype='application/octet-stream',chunksize=CHUNK,resumable=True))
        if saved.get('uri'):
            request.resumable_uri = saved['uri']
            # A status query, not a locally guessed offset, reconciles the server position.
            request._in_error_state = True
        response = None
        with self.stage('upload_drive_object', 'Sending a resumable object; acknowledged bytes update after each returned chunk.',
                        total_bytes=expected['size'], quiet=expected['size']<CHUNK) as progress:
            try:
                while response is None:
                    status, response = request.next_chunk(num_retries=5)
                    if request.resumable_uri:
                        saved['uri'] = request.resumable_uri
                        _write_private(journal, saved)
                    if status:
                        progress.transfer(status.resumable_progress)
                progress.transfer(expected['size'])
            except Exception as exc:
                # The final response may have been lost after the provider stored the file.
                found = self.children(parent, kind=kind, key=key)
                if not found:
                    status = getattr(getattr(exc, 'resp', None), 'status', None)
                    if status in (404,410):
                        saved.pop('uri',None); _write_private(journal,saved)
                    raise DriveStorageError('Resumable Drive upload incomplete (HTTP %s); exact local snapshot and upload journal retained.' % status) from None
                response = found[0]
        with self.stage('verify_uploaded_object', 'Checking Drive server checksums and rechecking the local source.',
                        total_bytes=expected['size'], quiet=expected['size']<CHUNK):
            observed = self.metadata(response['id'])
            self._verify(observed, expected, parent, kind, key)
            if _hashes(path) != expected:
                raise DriveStorageError('Upload source changed while transferring; no checkpoint pointer was advanced.')
        journal.unlink(missing_ok=True)
        return {**expected, 'file_id':observed['id']}

    def read(self, record, target):
        from googleapiclient.http import MediaIoBaseDownload
        target = Path(target); target.parent.mkdir(parents=True,exist_ok=True)
        expected = record['stored']
        current = self.metadata(expected['file_id'])
        self._verify(current, expected, record['parent'], record['kind'], record['key'])
        temp = target.with_name(target.name+'.drive_download')
        try:
            with self.stage('download_drive_object', 'Reading the committed recovery object.',
                            total_bytes=expected['size'], quiet=expected['size']<CHUNK) as progress:
                with temp.open('wb') as stream:
                    request = self.service.files().get_media(fileId=expected['file_id'])
                    download = MediaIoBaseDownload(stream,request,chunksize=CHUNK)
                    done = False
                    while not done:
                        status, done = download.next_chunk(num_retries=5)
                        if status:
                            progress.transfer(status.resumable_progress)
            with self.stage('verify_downloaded_object', 'Checking downloaded bytes against the committed checksums.',
                            total_bytes=expected['size'], quiet=expected['size']<CHUNK):
                if _hashes(temp) != {k:expected[k] for k in ('size','sha256','md5')}:
                    raise DriveStorageError('Downloaded Drive bytes failed checksum validation.')
            if record.get('codec') == 'gzip':
                unpack = target.with_name(target.name+'.drive_unpack')
                count=0; sha=hashlib.sha256()
                try:
                    with gzip.open(temp,'rb') as src, unpack.open('wb') as dst:
                        for block in iter(lambda:src.read(CHUNK),b''):
                            count+=len(block)
                            if count>record['size']: raise DriveStorageError('Compressed object exceeds its declared decoded size.')
                            sha.update(block);dst.write(block)
                    if count!=record['size'] or sha.hexdigest()!=record['sha256']:
                        raise DriveStorageError('Lossless decompression failed its original byte identity.')
                    unpack.replace(target)
                finally: unpack.unlink(missing_ok=True)
            else:
                if expected['sha256'] != record['sha256'] or expected['size'] != record['size']:
                    raise DriveStorageError('Native object descriptor differs from uploaded bytes.')
                temp.replace(target)
            return target
        finally:
            temp.unlink(missing_ok=True)

    def delete_owned(self, record):
        """Only caller-proven unreachable checkpoint objects in this managed tree."""
        try:
            value=self.service.files().get(fileId=record['stored']['file_id'],fields=FIELDS).execute(num_retries=5)
        except Exception as exc:
            if getattr(getattr(exc,'resp',None),'status',None)==404:
                return {'already_absent':True}
            raise DriveStorageError('Retirement verification failed; no unverified deletion attempted.') from None
        self._verify(value,record['stored'],record['parent'],record['kind'],record['key'])
        self._execute(self.service.files().delete(fileId=value['id']))
        return {'deleted':True}


def capacity(client, additional, *, phase, enforce=True):
    if type(additional) is not int or additional<0: raise ValueError('Invalid storage reservation.')
    q=client.quota(); fits=q['usage']+additional+MARGIN<=q['limit']
    report={'status':'completed','verified':True,'enforced':bool(enforce),
        'account_usage_observed':True,'sufficient_declared_budget':fits,'storage_backend':'google_drive',
        'phase':phase,'required_additional_bytes':additional,'minimum_free_margin_bytes':MARGIN,
        'observed_usage_bytes':q['usage'],'observed_capacity_bytes':q['limit'],
        'planning_shortfall_bytes':max(0,q['usage']+additional+MARGIN-q['limit']),
        'quota_observation':q,'atomic_quota_reservation':False}
    if enforce and not fits:
        raise DriveStorageError('Drive storage insufficient: %.2f GB used / %.2f GB limit, %.2f GB required plus %.2f GB margin. No new checkpoint pointer advanced; protected data retained.' %
                                (q['usage']/1e9,q['limit']/1e9,additional/1e9,MARGIN/1e9))
    return report


class Catalog:
    """Immutable Drive manifest chain; inherited objects resolve to a pinned HF snapshot."""
    def __init__(self, client, cfg, local, origin, *, create=True):
        self.client,self.cfg,self.local,self.origin=client,cfg,Path(local),origin
        self.campaign=cfg['campaign_hash']; self.repo_id=cfg['hf_cache_repo_id']
        self.local.mkdir(parents=True,exist_ok=True)
        root=cfg['drive_storage']['root_folder_id']
        self.folder=client.folder(root,'top512_'+self.campaign[:16],self.campaign,'campaign',create=create)
        self.objects=client.folder(self.folder,'objects',self.campaign,'objects',create=create)
        self.commits=client.folder(self.folder,'manifests',self.campaign,'manifests',create=create)
        self.cache={}
        if not self._commits():
            if not create: raise DriveStorageError('No Drive recovery state exists yet.')
            # Deliberately read without restore(): that method may replay a pending HF mutation.
            info=origin._repo_info(); state,state_hash=origin._read_state(info)
            entries={}
            for name,item in ds._files(info).items():
                lfs=ds.hub._field(item,'lfs') or {}
                entries[name]={'provider':'huggingface','repo_id':origin.repo_id,'revision':ds.hub._field(info,'sha'),
                    'name':name,'size':int(ds.hub._field(item,'size')),
                    'sha256':ds.hub._field(lfs,'sha256'),'git_blob_sha1':ds.hub._field(item,'blob_id'),
                    'lfs':copy.deepcopy(dict(lfs)) if isinstance(lfs,dict) else {'sha256':ds.hub._field(lfs,'sha256'),'size':ds.hub._field(lfs,'size')} }
            self._publish({'schema':VERSION,'campaign_hash':self.campaign,'repo_id':self.repo_id,
                'generation':0,'previous':None,'origin':{'repo_id':origin.repo_id,'commit_sha':ds.hub._field(info,'sha'),
                'state_sha256':state_hash,'sequence':state['sequence']},'files':entries,
                'message':'Pin existing HF recovery state; no payload copied or HF mutation performed.'})

    def _commits(self):
        rows=self.client.children(self.commits,kind='commit')
        grouped={}
        for row in rows:
            p=row.get('appProperties',{});key=p.get('rl43d_key','');gen=p.get('generation','')
            if not ds._SHA256.fullmatch(key) or not gen.isdigit(): raise DriveStorageError('Malformed managed commit metadata.')
            grouped.setdefault(int(gen),set()).add(key)
        if any(len(keys)>1 for keys in grouped.values()):
            raise DriveStorageError('Multiple Drive writers created a fork; all branches retained, cleanup disabled.')
        return sorted(rows,key=lambda r:(int(r['appProperties']['generation']),r['id']))

    def get(self, revision=None):
        if revision is not None and revision in self.cache:
            return revision,copy.deepcopy(self.cache[revision])
        rows=self._commits()
        if not rows: raise DriveStorageError('No verified Drive manifest exists.')
        if revision is None: row=rows[-1];revision=row['appProperties']['rl43d_key']
        else:
            matches=[r for r in rows if r['appProperties']['rl43d_key']==revision]
            if not matches: raise DriveStorageError('Requested immutable Drive manifest is absent.')
            row=matches[-1]
        if revision not in self.cache:
            expected={'size':int(row['size']),'md5':row['md5Checksum'],'sha256':row.get('sha256Checksum')}
            # Commit metadata is gzip; raw digest/length are in publisher-set properties.
            p=row['appProperties'];stored_sha=expected['sha256'] or p.get('stored_sha256')
            if not ds._SHA256.fullmatch(str(stored_sha)): raise DriveStorageError('Manifest checksum missing.')
            rec={'provider':'google_drive','parent':self.commits,'kind':'commit','key':revision,'codec':'gzip',
                 'size':int(p['raw_size']),'sha256':revision,
                 'stored':{**expected,'sha256':stored_sha,'file_id':row['id']}}
            path=self.local/('manifest_'+revision+'.json')
            self.client.read(rec,path)
            value=json.loads(path.read_text())
            if value.get('schema')!=VERSION or value.get('campaign_hash')!=self.campaign or value.get('repo_id')!=self.repo_id:
                raise DriveStorageError('Foreign Drive recovery manifest.')
            if type(value.get('generation')) is not int or value['generation']!=int(p['generation']):
                raise DriveStorageError('Manifest generation metadata disagrees with its verified content.')
            if hashlib.sha256(_canonical(value)).hexdigest()!=revision:
                raise DriveStorageError('Drive manifest canonical identity changed.')
            if value['generation']>0:
                prior={r['appProperties']['rl43d_key'] for r in rows if int(r['appProperties']['generation'])==value['generation']-1}
                if prior!={value['previous']}: raise DriveStorageError('Drive manifest chain is incomplete or branched.')
            self.cache[revision]=value
        return revision,copy.deepcopy(self.cache[revision])

    def _publish(self, value):
        raw=_canonical(value);sha=hashlib.sha256(raw).hexdigest()
        path=self.local/('commit_'+sha+'.json.gz')
        path.write_bytes(gzip.compress(raw,compresslevel=3,mtime=0))
        packed=_hashes(path)
        self.client.put(path,parent=self.commits,name='commit_%09d_%s.json.gz'%(value['generation'],sha),
            kind='commit',key=sha,properties={'generation':str(value['generation']),
                'raw_size':str(len(raw)),'stored_sha256':packed['sha256']})
        # Read back actual provider bytes; only then expose this commit to the caller.
        self.cache.pop(sha,None)
        revision,actual=self.get(sha)
        if actual!=value: raise DriveStorageError('Drive commit readback differs from proposed state.')
        if self.get()[0]!=sha: raise DriveStorageError('A concurrent Drive commit advanced the state.')
        return sha

    def assert_origin_unchanged(self, index=None):
        index=index or self.get()[1]
        observed=ds.hub._field(self.origin._repo_info(),'sha')
        if observed!=index['origin']['commit_sha']:
            raise ds.StoreConflictError('The original HF worker advanced after Drive migration; stop concurrent writers and reconcile before continuing. Neither history was deleted.')

    def info(self, revision=None):
        sha,index=self.get(revision);siblings=[]
        for name,r in index['files'].items():
            # Adapter inventory, NOT a claim these are actual Git LFS objects.
            lfs=r.get('lfs') if r['provider']=='huggingface' else {'size':r['size'],'sha256':r['sha256']}
            siblings.append({'rfilename':name,'size':r['size'],'blob_id':r.get('git_blob_sha1'),
                'lfs':lfs or None,'storage_provider':r['provider']})
        self.client.private_folder(self.folder)
        return {'id':self.repo_id,'sha':sha,'private':True,'siblings':siblings,
                'revision_kind':'drive_manifest_sha256','storage_backend':'google_drive'}

    def resolve(self,name,revision=None):
        _,index=self.get(revision)
        if name not in index['files']: raise DriveStorageError('Artifact absent from the committed Drive manifest: '+name)
        return copy.deepcopy(index['files'][name])

    def download(self, *, repo_id, filename, revision, **kwargs):
        if repo_id!=self.repo_id:
            return self.origin.publisher.download(repo_id=repo_id,filename=filename,revision=revision,**kwargs)
        r=self.resolve(filename,revision)
        if r['provider']=='huggingface':
            return self.origin.publisher.download(repo_id=r['repo_id'],repo_type='model',filename=r['name'],revision=r['revision'])
        path=self.local/'read_cache'/r['sha256']/Path(filename).name
        if path.is_file() and path.stat().st_size==r['size'] and ds.hub._sha256(path)==r['sha256']:
            return str(path)
        return str(self.client.read(r,path))

    def commit(self, *, additions, delete_names, parent_commit, message):
        sha,base=self.get()
        self.assert_origin_unchanged(base)
        if sha!=parent_commit: raise ds.StoreConflictError('Drive manifest advanced; original state was not overwritten.')
        if set(delete_names)-set(base['files']): raise DriveStorageError('Unknown artifact deletion requested.')
        if set(delete_names)&set(additions): raise DriveStorageError('A transaction cannot add and delete the same path.')
        needed=sum(Path(p).stat().st_size for p in additions.values())
        capacity(self.client,needed,phase='Drive transaction before payload transfer')
        updated=copy.deepcopy(base)
        for name,path in sorted(additions.items()):
            ds._name(name);path=Path(path);raw=ds._inventory_file(path);codec='identity';stored_path=path
            if path.suffix.lower() in TEXT_EXT and raw['size']>1024:
                zipped=self.local/('staged_'+raw['sha256']+'.gz')
                with path.open('rb') as src, zipped.open('wb') as dst:
                    with gzip.GzipFile(filename='',fileobj=dst,mode='wb',compresslevel=3,mtime=0) as gz:
                        shutil.copyfileobj(src,gz,CHUNK)
                if zipped.stat().st_size<raw['size']: codec='gzip';stored_path=zipped
            key=raw['sha256']+'-'+codec
            stored=self.client.put(stored_path,parent=self.objects,name=key+'.blob',kind='object',key=key)
            updated['files'][name]={'provider':'google_drive','parent':self.objects,'kind':'object','key':key,
                'codec':codec,**raw,'stored':stored}
        for name in delete_names: updated['files'].pop(name)
        updated.update(generation=base['generation']+1,previous=sha,message=str(message)[:240])
        # Compare again after uploads; a changed parent is a conflict, not a blind retry.
        if self.get()[0]!=sha: raise ds.StoreConflictError('Drive parent changed while payloads uploaded; all uploads retained.')
        return {'oid':self._publish(updated),'storage_backend':'google_drive','revision_kind':'drive_manifest_sha256'}


class _DrivePublisher:
    def __init__(self, catalog, source):
        self.catalog,self.repo_id=catalog,catalog.repo_id
        self.download=catalog.download;self.config=source.config
        class Api:
            def __getattr__(self,name): return getattr(source.api,name)
            def repo_info(self,repo_id,**kwargs):
                if repo_id==catalog.repo_id: return catalog.info(kwargs.get('revision'))
                return source.api.repo_info(repo_id=repo_id,**kwargs)
        self.api=Api()
    def commit(self,**kwargs): return self.catalog.commit(**kwargs)


class DriveStore(ds.Store):
    """Reuse existing transaction/checkpoint validators with Drive-backed transport."""
    def __init__(self,output,cfg,*,restore=True,client=None,origin=None,**kwargs):
        source=origin or ds.Store(output,cfg,restore=False)
        local=Path(output)/'.drive_storage'/cfg['campaign_hash'][:16]
        self.drive_client=client or DriveClient(local/'sessions')
        self.catalog=Catalog(self.drive_client,cfg,local,source,create=restore)
        self.hf_origin=source
        self.catalog.assert_origin_unchanged()
        scoped=copy.deepcopy(cfg)
        # Only native HF object retirement is disabled. Logical three-slot
        # checkpoint protection/pruning in the unchanged trainer still applies.
        scoped['native_checkpoint_retention']={**scoped.get('native_checkpoint_retention',{}),'enabled':False}
        super().__init__(output,scoped,publisher=_DrivePublisher(self.catalog,source.publisher),restore=False,**kwargs)
        # Keep pending Hub transactions separately. They are imported only if
        # their base matches the exact pinned HF state. Original bytes survive.
        old=self.journal_path
        self.internal=local/'store';self.internal.mkdir(parents=True,exist_ok=True)
        self.local_state=self.internal/'state.json';self.journal_path=self.internal/'pending_transaction.json'
        self._origin_pending=old
        if restore:
            self.restore()
            self.retire_obsolete_checkpoints()

    def restore(self):
        # Existing pending HF save is safe to replay through Drive only when
        # its exact state predecessor matches the imported authoritative state.
        if self._origin_pending.exists() and not self.journal_path.exists():
            pending=ds._read_local_json(self._origin_pending)
            info=self._repo_info();state,h=self._read_state(info)
            if pending.get('base_state_sha256')==h:
                ds._write_json(self.journal_path,pending)
            elif pending.get('next_state_sha256')!=h and state.get('sequence',0)<=pending.get('base_sequence',-1):
                raise DriveStorageError('Pending HF transaction cannot be reconciled with imported state; all files preserved.')
        return super().restore()

    def _hydrate(self,name,entry,target):
        r=self.catalog.resolve(entry['remote_path'],self.head) if entry['remote_path'] in ds._files(self._info) else None
        if r and r['provider']=='google_drive':
            self.drive_client.read(r,target)
            if ds.hub._sha256(target)!=entry['sha256']: raise DriveStorageError('Hydration byte identity failed.')
            return
        return super()._hydrate(name,entry,target)

    def _finish_receipt(self,plan,info,*,reconciled):
        # Preserve legacy receipt keys for validators, explicitly label their namespace.
        quiet=self._emit
        self._emit=lambda *a,**k:None
        try: receipt=super()._finish_receipt(plan,info,reconciled=reconciled)
        finally:self._emit=quiet
        receipt.update(storage_backend='google_drive',revision_kind='drive_manifest_sha256',
            drive_folder_id=self.catalog.folder,hub_cache_mutated=False,
            historical_payload_recoverability='retired ordinary checkpoints unavailable; evidence preserved')
        ds._write_json(self.internal/'latest_receipt.json',receipt)
        self._emit('[Drive store] STATE_VERIFIED sequence=%s; manifest=%s; no HF cache upload'%
                   (receipt['sequence'],receipt['commit_sha']),flush=True)
        return receipt

    def storage_preflight(self,required_additional_bytes=0,*,phase='Drive checkpoint',enforce=True):
        result=capacity(self.drive_client,int(required_additional_bytes),phase=phase,enforce=enforce)
        ds._write_json(self.output/'storage_capacity_preflight.json',result)
        return result

    def remove(self,paths,label='Retire only unreferenced Drive checkpoint payloads'):
        # Thread lock is reentrant; the base method owns the cross-process lock.
        with self._lock:
            self.assert_current_remote_state()
            names=set()
            for path in paths:
                name=self.reader.relative(path)
                if not name.startswith('v6_training/checkpoints/'):
                    raise ds.StoreIntegrityError('Drive retention is limited to native training checkpoints.')
                names.update(n for n in self.state['files'] if n==name or n.startswith(name.rstrip('/')+'/'))
            if names & self._checkpoint_inventory(self.state):
                raise ds.StoreIntegrityError('Cannot retire an authoritative latest/selected checkpoint.')
            candidates=[]
            for name in sorted(names):
                entry=self.state['files'][name]
                if not self._payload_name(name): continue
                r=self.catalog.resolve(entry['remote_path'],self.head)
                if r['provider']=='google_drive': candidates.append({'logical':name,'record':r})
            if candidates:
                intent={'schema':VERSION,'campaign_hash':self.semantic_hash,'objects':candidates,
                        'state_before':self.state_sha256,'scope':'newly created Drive native checkpoint binaries only'}
                key=hashlib.sha256(_canonical(intent)).hexdigest()
                path=self.output/'workflow/drive_retirement_intents'/(key+'.json')
                ds._write_json(path,intent)
                super().save([path],None,'Persist exact Drive checkpoint retirement intent')
            receipt=super().remove(paths,label=label)
            receipt['drive_retirement']=self.retire_obsolete_checkpoints()
            return receipt

    @staticmethod
    def _payload_name(name):
        return bool(re.fullmatch(r'v6_training/checkpoints/slot_[abc]/(?:model/.*\.safetensors|optimizer_rng/.*\.bin|.*\.safetensors)',name))

    def retire_obsolete_checkpoints(self):
        if self.journal_path.exists():
            return {'deleted_objects':0,'reason':'active_transaction_protected','hf_objects_deleted':0}
        self.assert_current_remote_state();self._checkpoint_inventory(self.state)
        intents=sorted(n for n in self.state['files'] if n.startswith('workflow/drive_retirement_intents/'))
        total=0
        for name in intents:
            done='workflow/drive_retirement_receipts/'+Path(name).name
            if done in self.state['files']: continue
            intent=self.reader.json(name)
            if intent.get('schema')!=VERSION or intent.get('campaign_hash')!=self.semantic_hash:
                raise DriveStorageError('Foreign Drive retirement intent; no cleanup permitted.')
            self.assert_current_remote_state();_,index=self.catalog.get()
            protected={r['stored']['file_id'] for r in index['files'].values() if r['provider']=='google_drive'}
            rows=intent['objects'];retired=[];shared=[]
            if any(r['logical'] in self.state['files'] for r in rows): continue
            for row in rows:
                r=row['record']
                if (not self._payload_name(row['logical']) or r.get('provider')!='google_drive'
                    or r.get('parent')!=self.catalog.objects or r.get('kind')!='object'):
                    raise DriveStorageError('Retirement leaves the exact owned checkpoint scope.')
                if r['stored']['file_id'] in protected:
                    shared.append(r['stored']['file_id']);continue
                self.drive_client.delete_owned(r)
                retired.append({'file_id':r['stored']['file_id'],'sha256':r['sha256'],'bytes':r['stored']['size']})
            value={'schema':VERSION,'storage_backend':'google_drive','intent':name,'objects':retired,
                'shared_objects_retained':shared,'hf_objects_deleted':0,'scientific_evidence_deleted':False,
                'billing_reclamation_measured':False}
            path=ds._write_json(self.output/done,value)
            super().save([path],None,'Record exact obsolete Drive checkpoint retirement')
            total+=len(retired)
        return {'deleted_objects':total,'hf_objects_deleted':0}

    def reconcile(self):
        result=super().reconcile()
        result.update(storage_backend='google_drive',revision_kind='drive_manifest_sha256')
        return result


def open_store(output,cfg,**kwargs):
    return DriveStore(output,cfg,**kwargs) if cfg.get('drive_storage',{}).get('enabled') else ds.Store(output,cfg,**kwargs)


@contextmanager
def _preflight_stage(client, output_dir, operation, detail):
    stage = getattr(client, 'stage', None)
    context = stage(operation, detail) if callable(stage) else _DriveProgress(
        Path(output_dir)/'drive_access', operation, detail)
    with context:
        yield


def prepare_drive(config,output_dir,*,client=None,checkpoint_estimate=None,origin=None):
    """Colab authorization and quota check; no model or Drive payload upload."""
    print('[Drive preflight] Checking Google authorization, checkpoint folder, and capacity; payload upload has not started.', flush=True)
    client=client or DriveClient(Path(output_dir)/'drive_access',authenticate=True)
    root=config['drive_storage']['root_folder_id']
    with _preflight_stage(client, output_dir, 'checkpoint_folder', 'Verifying the private checkpoint destination is writable.'):
        client.private_folder(root)
    if checkpoint_estimate is None:
        with _preflight_stage(client, output_dir, 'checkpoint_capacity_estimate', 'Reading source-model metadata to size a complete checkpoint.'):
            from v6_storage_access import _checkpoint_plan, _factory
            checkpoint_estimate=_checkpoint_plan(_factory(os.environ['HF_TOKEN']))['checkpoint_planning_bytes']
    if type(checkpoint_estimate) is not int or checkpoint_estimate<=0:
        raise DriveStorageError('A positive full-checkpoint sizing estimate is required.')
    # Existing managed checkpoint bytes already count in account usage; never
    # budget the entire retained peak AGAIN on every resume.
    existing_checkpoint_bytes=0
    with _preflight_stage(client, output_dir, 'existing_checkpoint_inventory', 'Checking already stored campaign checkpoints before reserving space.'):
        if client.children(root,kind='campaign',key=config['campaign_hash']):
            source=origin or ds.Store(config['output_dir'],config,restore=False)
            catalog=Catalog(client,config,Path(output_dir)/'drive_capacity_read',source,create=False)
            _,index=catalog.get();catalog.assert_origin_unchanged(index)
            view=ds.Store(source.output,config,publisher=_DrivePublisher(catalog,source.publisher),restore=False)
            state,_=view._read_state(catalog.info())
            seen={}
            for name,entry in state['files'].items():
                if not DriveStore._payload_name(name):continue
                r=index['files'].get(entry['remote_path'],{})
                if r.get('provider')=='google_drive':
                    seen[r['stored']['file_id']]=r['stored']['size']
            existing_checkpoint_bytes=sum(seen.values())
    peak=3*checkpoint_estimate
    reserve=int(config.get('estimated_new_evidence_reserve_bytes',8*2**30))
    if reserve<0:raise DriveStorageError('Negative evidence reserve is invalid.')
    required=max(0,peak-existing_checkpoint_bytes)+reserve
    with _preflight_stage(client, output_dir, 'google_storage_quota', 'Checking actual Google account usage against the protected checkpoint peak.'):
        report=capacity(client,required,phase='Drive protected peak: latest + selected + incoming + evidence')
    report.update(checkpoint_planning_bytes=checkpoint_estimate,retained_peak_bytes=peak,
                  existing_managed_native_bytes=existing_checkpoint_bytes,new_evidence_reserve_bytes=reserve)
    ds._write_json(Path(output_dir)/'drive_storage_access.json',report)
    print('[Drive storage] %.2f GB used / %.2f GB limit; %.2f GB additional protected-peak budget plus 2 GB margin. '
          'Existing Hugging Face evidence stays read-only.'%(report['observed_usage_bytes']/1e9,
          report['observed_capacity_bytes']/1e9,required/1e9),flush=True)
    return report
