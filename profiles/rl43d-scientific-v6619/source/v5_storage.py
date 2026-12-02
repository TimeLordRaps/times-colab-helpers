"""Verified, resumable experiment state alongside mandatory model checkpoints.

CampaignStore.state is a JSON dict. save(paths, state_updates, label) publishes
an atomic state pointer plus one archive of changed files to the private cache
when one is configured. Routine adapter checkpoints also stay in that cache;
the final full-model export and reports use model_publisher.
Restores download only chunks containing the current version of a file, not
every historical optimizer snapshot. Every persisted file is bound by size
and SHA-256.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
import uuid
import zipfile
import v5_hub as hub

SCHEMA='rl43d-campaign-state-v5.0'
STATE_REMOTE='campaign/state.json'
MAX_STATE_BYTES=32*1024**2
MAX_ARCHIVE_MEMBERS=20000
MAX_UNCOMPRESSED_BYTES=8*1024**3
MAX_ARCHIVE_BYTES=MAX_UNCOMPRESSED_BYTES+64*1024**2
RESERVED_STATE_FIELDS=frozenset({'schema','campaign_hash','files','chunks','sequence'})


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex[:8])
    try:
        temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def merge_dict(previous,updates):
    result=copy.deepcopy(previous)
    for key,value in (updates or {}).items():
        if isinstance(value,dict) and isinstance(result.get(key),dict):result[key]=merge_dict(result[key],value)
        else:result[key]=copy.deepcopy(value)
    return result


def safe_member(name):
    """Require one canonical, relative POSIX file name, without path aliases."""
    if not isinstance(name,str) or not name or '\\' in name:return False
    if any(ord(char)<32 or ord(char)==127 for char in name):return False
    return all(part not in ('','.','..') and ':' not in part for part in name.split('/'))


def _size_digest(record,*,allow_empty=True,maximum=MAX_UNCOMPRESSED_BYTES):
    if not isinstance(record,dict):raise RuntimeError('Invalid persisted checksum metadata.')
    size=record.get('size');digest=record.get('sha256')
    if isinstance(size,bool) or not isinstance(size,int) or size<(0 if allow_empty else 1) or size>maximum:
        raise RuntimeError('Invalid persisted size metadata.')
    if not isinstance(digest,str) or re.fullmatch(r'[0-9a-f]{64}',digest) is None:
        raise RuntimeError('Invalid persisted SHA-256 metadata.')


def _owned_path(root,relative,*,create_parents=False,allow_directory=False):
    """Check ancestors before mkdir/read; a link must never redirect state IO."""
    if not safe_member(relative):raise RuntimeError('Invalid owned state path: '+str(relative))
    cursor=root;parts=relative.split('/')
    for index,part in enumerate(parts):
        cursor=cursor/part;last=index==len(parts)-1
        if cursor.is_symlink():raise RuntimeError('Owned state path includes a symlink: '+relative)
        if cursor.exists():
            valid=(cursor.is_file() or (allow_directory and cursor.is_dir())) if last else cursor.is_dir()
            if not valid:raise RuntimeError('Owned state path has an unexpected file type: '+relative)
        elif not last and create_parents:cursor.mkdir()
    return cursor


def _owned_root(destination):
    path=Path(destination)
    if path.is_symlink():raise RuntimeError('Owned destination is a symlink.')
    root=path.resolve();root.mkdir(parents=True,exist_ok=True)
    if not root.is_dir():raise RuntimeError('Owned destination is not a directory.')
    return root


def checked_extract(archive,destination,required,max_uncompressed=MAX_UNCOMPRESSED_BYTES):
    """Verify all required bytes before replacing any destination files.

    Unreferenced members are never restored. A set-backed name index keeps the
    4,146-row source/preview archive linear in its number of files.
    """
    if not isinstance(required,dict):raise RuntimeError('Invalid required resume-member index.')
    if isinstance(max_uncompressed,bool) or not isinstance(max_uncompressed,int) or max_uncompressed<1:
        raise RuntimeError('Invalid resume archive size bound.')
    root=_owned_root(destination)
    try:
        with zipfile.ZipFile(archive) as z:
            infos=z.infolist()
            if len(infos)>MAX_ARCHIVE_MEMBERS or sum(x.file_size for x in infos)>max_uncompressed:
                raise RuntimeError('Resume archive exceeds its declared bounds.')
            by_name={x.filename:x for x in infos}
            if len(by_name)!=len(infos):raise RuntimeError('Duplicate members in resume archive.')
            for info in infos:
                kind=stat.S_IFMT(info.external_attr>>16)
                if not safe_member(info.filename) or info.orig_filename!=info.filename or info.is_dir() or kind not in (0,stat.S_IFREG):
                    raise RuntimeError('Unsafe resume archive member.')
            for relative,expected in required.items():
                if not safe_member(relative) or relative not in by_name:
                    raise RuntimeError('Required resume member missing or invalid: '+str(relative))
                _size_digest(expected,maximum=max_uncompressed)
                if by_name[relative].file_size!=expected['size']:raise RuntimeError('Resume member size mismatch: '+relative)
                _owned_path(root,relative)
            with tempfile.TemporaryDirectory(prefix='campaign_extract_',dir=root) as temporary:
                staging=Path(temporary)
                for relative,expected in required.items():
                    target=_owned_path(staging,relative,create_parents=True);digest=hashlib.sha256();count=0
                    with z.open(by_name[relative]) as source,target.open('wb') as output:
                        for block in iter(lambda:source.read(1024*1024),b''):
                            count+=len(block)
                            if count>expected['size']:raise RuntimeError('Resume member expanded beyond its indexed size: '+relative)
                            digest.update(block);output.write(block)
                    if count!=expected['size'] or digest.hexdigest()!=expected['sha256']:
                        raise RuntimeError('Resume member checksum mismatch: '+relative)
                for relative in required:
                    target=_owned_path(root,relative,create_parents=True)
                    (staging/relative).replace(target)
    except (zipfile.BadZipFile,EOFError) as exc:
        raise RuntimeError('Invalid or corrupt resume archive: '+str(exc)) from exc


class CampaignStore:
    def __init__(self,config,output_dir,*,publisher=None,restore=True):
        self.config=dict(config);self.output=_owned_root(output_dir)
        _owned_path(self.output,'hub',allow_directory=True).mkdir(exist_ok=True)
        if publisher is not None:
            self.publisher=publisher;self.model_publisher=publisher
        elif config.get('hf_cache_repo_id'):
            if config['hf_cache_repo_id']==config.get('hf_repo_id'):
                raise RuntimeError('Campaign cache and model repositories must be distinct.')
            self.publisher=hub.HubPublisher(hub.cache_config(config),self.output)
            self.model_publisher=hub.HubPublisher(config,self.output)
            self.model_publisher.receipts=self.publisher.receipts
        else:
            self.publisher=hub.HubPublisher(config,self.output);self.model_publisher=self.publisher
        self.local_state=self.output/'campaign_state.json'
        self.semantic_hash=str(config['campaign_hash'])
        self.state={'schema':SCHEMA,'campaign_hash':self.semantic_hash,'phase_statuses':{},'files':{},'chunks':{},'sequence':0}
        if restore:self.restore()

    def _validate_state(self,state):
        if not isinstance(state,dict) or state.get('schema')!=SCHEMA or state.get('campaign_hash')!=self.semantic_hash:
            raise RuntimeError('Stored campaign does not match this notebook configuration.')
        if not isinstance(state.get('files'),dict) or not isinstance(state.get('chunks'),dict):raise RuntimeError('Invalid campaign file index.')
        if isinstance(state.get('sequence'),bool) or not isinstance(state.get('sequence'),int) or state['sequence']<0:
            raise RuntimeError('Invalid campaign sequence metadata.')
        if not isinstance(state.get('phase_statuses'),dict):raise RuntimeError('Invalid campaign phase status index.')
        for chunk_id,item in state['chunks'].items():
            if not isinstance(chunk_id,str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}',chunk_id) is None:
                raise RuntimeError('Invalid campaign archive identifier.')
            _size_digest(item,allow_empty=False,maximum=MAX_ARCHIVE_BYTES)
            if item.get('path')!='campaign/chunks/'+chunk_id+'.zip':raise RuntimeError('Invalid campaign archive path.')
        for path,item in state['files'].items():
            if not safe_member(path) or not isinstance(item,dict) or not isinstance(item.get('chunk'),str) or item['chunk'] not in state['chunks']:
                raise RuntimeError('Invalid stored campaign file reference.')
            _size_digest(item)
        return state

    def restore(self):
        info=self.publisher._latest()
        remote_files={hub._field(item,'rfilename'):item for item in (hub._field(info,'siblings') or [])}
        if STATE_REMOTE not in remote_files:
            atomic_json(self.local_state,self.state);return self.state
        revision=hub._field(info,'sha')
        state,_=hub._read_remote_json(self.publisher.download,self.publisher.repo_id,STATE_REMOTE,revision,
                                     remote_files[STATE_REMOTE],limit=MAX_STATE_BYTES)
        self._validate_state(state)
        needed={}
        for relative,item in state['files'].items():
            path=_owned_path(self.output,relative)
            if path.is_file() and path.stat().st_size==item['size'] and sha256(path)==item['sha256']:continue
            needed.setdefault(item['chunk'],{})[relative]=item
        # A failed later download must not leave files from an unverified newer
        # state mixed into the last usable local checkpoint.
        receipts=None
        with tempfile.TemporaryDirectory(prefix='campaign_restore_',dir=self.output/'hub') as temporary:
            staging=Path(temporary)
            for chunk_id,members in needed.items():
                descriptor=state['chunks'][chunk_id];name=descriptor['path']
                if name not in remote_files:raise RuntimeError('A required campaign archive is missing on the Hub.')
                remote_size=hub._field(remote_files[name],'size')
                if isinstance(remote_size,bool) or not isinstance(remote_size,int) or remote_size!=descriptor['size']:
                    raise RuntimeError('Remote campaign archive size metadata does not match its state index.')
                cached=Path(hub._retry(lambda: self.publisher.download(repo_id=self.publisher.repo_id,filename=name,revision=revision,repo_type='model')))
                if not cached.is_file() or cached.stat().st_size!=descriptor['size'] or sha256(cached)!=descriptor['sha256']:
                    raise RuntimeError('Downloaded campaign archive failed checksum verification.')
                checked_extract(cached,staging,members)
            index_name='hub/checkpoint_receipts.json'
            if index_name in state['files']:
                index_path=staging/index_name if (staging/index_name).is_file() else self.output/index_name
                receipts=json.loads(index_path.read_text(encoding='utf-8'))
                if not isinstance(receipts,list) or any(not isinstance(item,dict) or item.get('verified') is not True or
                    item.get('repo_id')!=self.publisher.repo_id or not isinstance(item.get('commit_sha'),str) or
                    re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}',item['commit_sha']) is None for item in receipts):
                    raise RuntimeError('Invalid restored checkpoint receipt index.')
            for members in needed.values():
                for relative in members:
                    target=_owned_path(self.output,relative,create_parents=True)
                    (staging/relative).replace(target)
        atomic_json(self.local_state,state);self.state=state
        if receipts is not None:
            self.model_publisher.receipts=receipts;self.publisher.receipts=receipts
        atomic_json(self.output/'hub'/'campaign_restore_receipt.json',{'verified':True,'repo_id':self.publisher.repo_id,
                    'commit_sha':revision,'restored_chunks':len(needed),'current_files':len(state['files'])})
        print('[resume] verified state '+str(state['sequence'])+'; restored '+str(len(needed))+' current archive(s)',flush=True)
        return self.state

    def save(self,paths=(),state_updates=None,label='campaign progress'):
        self._validate_state(self.state)
        if state_updates is not None and not isinstance(state_updates,dict):raise RuntimeError('Campaign state updates must be an object.')
        if RESERVED_STATE_FIELDS.intersection(state_updates or {}):raise RuntimeError('Campaign state updates cannot replace the owned persistence index.')
        next_state=merge_dict(self.state,state_updates)
        next_state['sequence']=int(self.state.get('sequence',0))+1
        next_state['updated_at_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());next_state['last_save_label']=str(label)
        selected={}
        if isinstance(paths,(str,Path)):paths=(paths,)
        for supplied in paths:
            candidate=Path(supplied)
            if not candidate.is_absolute():candidate=self.output/candidate
            try:relative_candidate=candidate.relative_to(self.output).as_posix()
            except ValueError as exc:raise RuntimeError('Persisted state must stay inside the campaign output directory.') from exc
            if candidate!=self.output:_owned_path(self.output,relative_candidate,allow_directory=True)
            candidates=candidate.rglob('*') if candidate.is_dir() else [candidate]
            for file in candidates:
                if file.is_symlink():raise RuntimeError('Refusing a symlink in owned persisted state.')
                if not file.is_file():continue
                relative=file.relative_to(self.output).as_posix()
                _owned_path(self.output,relative)
                digest=sha256(file);size=file.stat().st_size;old=self.state.get('files',{}).get(relative,{})
                if old.get('sha256')==digest and old.get('size')==size:continue
                selected[relative]={'path':file,'sha256':digest,'size':size}
        if len(selected)>MAX_ARCHIVE_MEMBERS or sum(item['size'] for item in selected.values())>MAX_UNCOMPRESSED_BYTES:
            raise RuntimeError('Changed campaign files exceed the supported archive bounds; publish smaller batches.')
        with tempfile.TemporaryDirectory(prefix='campaign_publish_',dir=self.output/'hub') as temporary:
            staging=Path(temporary)
            if selected:
                chunk_id=f"{next_state['sequence']:07d}_"+uuid.uuid4().hex[:12];remote_name='campaign/chunks/'+chunk_id+'.zip'
                archive=staging/remote_name;archive.parent.mkdir(parents=True)
                with zipfile.ZipFile(archive,'w',allowZip64=True) as z:
                    for relative,item in sorted(selected.items()):
                        compression=zipfile.ZIP_STORED if item['path'].suffix in ('.pt','.safetensors','.bin','.png','.jpg') else zipfile.ZIP_DEFLATED
                        info=zipfile.ZipInfo(relative);info.compress_type=compression;info.create_system=3
                        info.external_attr=(stat.S_IFREG|0o600)<<16;digest=hashlib.sha256();count=0
                        _owned_path(self.output,relative)
                        with item['path'].open('rb') as source,z.open(info,'w',force_zip64=True) as target:
                            for block in iter(lambda:source.read(1024*1024),b''):
                                count+=len(block);digest.update(block);target.write(block)
                        if count!=item['size'] or digest.hexdigest()!=item['sha256']:
                            raise RuntimeError('A campaign file changed during persistence: '+relative)
                next_state['chunks'][chunk_id]={'path':remote_name,'size':archive.stat().st_size,'sha256':sha256(archive)}
                for relative,item in selected.items():next_state['files'][relative]={'chunk':chunk_id,'size':item['size'],'sha256':item['sha256']}
            needed={item['chunk'] for item in next_state['files'].values()}
            next_state['chunks']={key:value for key,value in next_state['chunks'].items() if key in needed}
            self._validate_state(next_state);atomic_json(staging/STATE_REMOTE,next_state)
            if (staging/STATE_REMOTE).stat().st_size>MAX_STATE_BYTES:raise RuntimeError('Campaign state exceeds its remote readback limit.')
            expected=hub._inventory(staging);prior=self.publisher._latest()
            # The parent-commit gate protects the interval after this read. It
            # cannot by itself detect a second worker that already advanced the
            # campaign while this instance was computing from an older state.
            # Compare the actual campaign base, allowing unrelated Hub commits.
            self.assert_current_remote_state(prior)
            revision=hub._upload_verified(self.publisher.api,self.publisher.download,self.publisher.repo_id,staging,expected,
                message='RL43D V5 '+str(label)[:80],previous_info=prior)
        if not isinstance(revision,str) or re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}',revision) is None:
            raise RuntimeError('Campaign publication did not return an immutable verified commit.')
        atomic_json(self.local_state,next_state);self.state=next_state
        receipt={'status':'CAMPAIGN_STATE_VERIFIED','verified':True,'repo_id':self.publisher.repo_id,'commit_sha':revision,
                 'sequence':next_state['sequence'],'changed_files':len(selected),'label':str(label)}
        atomic_json(self.output/'hub'/'campaign_receipt.json',receipt)
        print('[Hub] CAMPAIGN_STATE_VERIFIED '+str(label)+' @ '+revision,flush=True)
        return receipt

    def assert_current_remote_state(self,info=None):
        """Refuse to overwrite campaign progress produced by another worker.

        Checkpoint/report uploads can create unrelated repository commits, so
        comparing only repository HEAD would reject legitimate saves. Compare
        the verified state object at that immutable HEAD instead. Missing or
        divergent established state requires a fresh restore, never a merge.
        """
        self._validate_state(self.state)
        info=self.publisher._latest() if info is None else info
        remote_files={hub._field(item,'rfilename'):item for item in (hub._field(info,'siblings') or [])}
        if STATE_REMOTE not in remote_files:
            if self.state.get('sequence') or self.state.get('files') or self.state.get('chunks'):
                raise RuntimeError('Established campaign state disappeared remotely; refusing to overwrite or restart it.')
            return info
        revision=hub._field(info,'sha')
        remote,_=hub._read_remote_json(self.publisher.download,self.publisher.repo_id,STATE_REMOTE,revision,
                                      remote_files[STATE_REMOTE],limit=MAX_STATE_BYTES)
        self._validate_state(remote)
        if remote!=self.state:
            raise RuntimeError('Campaign state advanced or changed since this worker restored it. '
                               'Refusing to overwrite newer progress; resume from a fresh verified restore.')
        return info

    def publish_checkpoint(self,path,*,stage,tag,metadata=None,state_paths=(),state_updates=None):
        receipt=self.publisher.publish_checkpoint(path,stage=stage,tag=tag,metadata=metadata)
        if not isinstance(receipt,dict) or receipt.get('verified') is not True or receipt.get('repo_id')!=self.publisher.repo_id:
            raise RuntimeError('Adapter checkpoint publication was not verified for the resume repository.')
        self.model_publisher.receipts=self.publisher.receipts
        updates=merge_dict(state_updates or {},{'last_verified_checkpoint':receipt})
        # HubPublisher is initialized before restore in a fresh runtime. Keep
        # its complete receipt history in the same verified campaign snapshot.
        if isinstance(state_paths,(str,Path)):state_paths=(state_paths,)
        paths=list(state_paths)+[self.output/'hub'/'checkpoint_receipts.json',self.output/'hub'/'latest_checkpoint_receipt.json']
        for required in paths[-2:]:
            if not required.is_file() or required.is_symlink():raise RuntimeError('Verified checkpoint receipt files are missing.')
        self.save(paths,updates,label='checkpoint '+str(stage)+'/'+str(tag));return receipt

    def download_checkpoint(self,receipt,destination):
        if not isinstance(receipt,dict) or receipt.get('verified') is not True or receipt.get('repo_id')!=self.publisher.repo_id:
            raise RuntimeError('A verified checkpoint receipt for this campaign is required.')
        revision=receipt.get('commit_sha');files=receipt.get('files')
        if not isinstance(revision,str) or re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}',revision) is None:
            raise RuntimeError('An immutable checkpoint commit is required.')
        if not isinstance(files,dict) or not {'adapter_config.json','adapter_model.safetensors'}<=files.keys():
            raise RuntimeError('The verified receipt does not include adapter configuration and weights.')
        allowed={'adapter_config.json','adapter_model.safetensors','tokenizer.json','tokenizer_config.json','chat_template.jinja','processor_config.json','preprocessor_config.json','generation_contract.json','experiment_config.json','training_metadata.json'}
        selected={}
        for name,metadata in files.items():
            if not safe_member(name):raise RuntimeError('Invalid checkpoint artifact path.')
            if name in allowed:
                _size_digest(metadata,allow_empty=False);selected[name]=metadata
        destination=_owned_root(destination)
        for name in selected:_owned_path(destination,name)
        with tempfile.TemporaryDirectory(prefix='checkpoint_restore_',dir=destination) as temporary:
            staging=Path(temporary)
            for name,metadata in selected.items():
                source=Path(hub._retry(lambda: self.publisher.download(repo_id=self.publisher.repo_id,filename=name,revision=revision,repo_type='model')))
                if not source.is_file() or source.stat().st_size!=metadata['size'] or sha256(source)!=metadata['sha256']:
                    raise RuntimeError('Pinned checkpoint bytes failed verification: '+name)
                shutil.copyfile(source,staging/name)
                if (staging/name).stat().st_size!=metadata['size'] or sha256(staging/name)!=metadata['sha256']:
                    raise RuntimeError('Checkpoint changed while it was being copied: '+name)
            for name in selected:(staging/name).replace(_owned_path(destination,name))
        return destination
