"""Pinned public runtime assets. Normal TLS verification is always retained."""
from __future__ import annotations
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import stat
import sys
import tempfile
import time
import urllib.request
import zipfile

THREE_URL='https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js'
THREE_SHA256='76dea8151bc9352aef3528b4262e249b2604f62543828328db978d060d61a495'
THREE_SIZE=1272972
BROWSER_VERSION='156.0.8078.4'
BROWSER_REVISION='1248'
BROWSER_URL='https://storage.googleapis.com/chrome-for-testing-public/'+BROWSER_VERSION+'/linux64/chrome-headless-shell-linux64.zip'
BROWSER_SHA256='c3e50596aef52c58f8fda3c6b3411c33d34c88b177b3ed1c2243359fd3b8ba20'
BROWSER_SIZE=125797539


def download_verified(url,path,expected_digest,expected_size):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def valid(candidate):
        return candidate.is_file() and candidate.stat().st_size==expected_size and hashlib.sha256(candidate.read_bytes()).hexdigest()==expected_digest
    if valid(path):return path
    last=None
    for attempt in range(3):
        temporary=path.with_name(path.name+'.download')
        try:
            digest=hashlib.sha256();size=0
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'RL43D-V5-runtime/1.0'}),timeout=120) as response,temporary.open('wb') as out:
                for block in iter(lambda:response.read(1024*1024),b''):
                    size+=len(block)
                    if size>expected_size:raise RuntimeError('Public runtime asset exceeded its pinned size.')
                    digest.update(block);out.write(block)
            if size!=expected_size or digest.hexdigest()!=expected_digest:raise RuntimeError('Public runtime asset failed its pinned size/SHA-256 check.')
            temporary.replace(path);return path
        except Exception as exc:
            last=exc;temporary.unlink(missing_ok=True)
            if attempt<2:time.sleep(2*(attempt+1))
    raise RuntimeError('Could not retrieve the exact pinned public runtime asset: '+str(last)) from None


def prepare_three(output):
    folder=Path(output)/'assets';path=folder/'three_0.160.0.module.js'
    download_verified(THREE_URL,path,THREE_SHA256,THREE_SIZE)
    metadata={'url':THREE_URL,'sha256':THREE_SHA256,'bytes':THREE_SIZE,'tls_verification_disabled':False,
        'serving':'The shared renderer fulfills this exact original module URL with the verified local bytes. Source HTML remains unchanged.'}
    (folder/'three_manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return path


def install_browser_mirror(root):
    """Fallback for the exact Playwright headless shell, without unofficial binaries."""
    if importlib.metadata.version('playwright')!='1.64.1':raise RuntimeError('Pinned browser mirror requires Playwright 1.64.1.')
    spec=importlib.util.find_spec('playwright');package=Path(spec.origin).parent
    manifest=json.loads((package/'driver/package/browsers.json').read_text())
    expected=next(x for x in manifest['browsers'] if x['name']=='chromium-headless-shell')
    if str(expected['revision'])!=BROWSER_REVISION or expected['browserVersion']!=BROWSER_VERSION:
        raise RuntimeError('Installed Playwright browser descriptor differs from the verified mirror artifact.')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    archive=download_verified(BROWSER_URL,root/'headless_shell_1248.zip',BROWSER_SHA256,BROWSER_SIZE)
    target=root/('chromium_headless_shell-'+BROWSER_REVISION)
    with tempfile.TemporaryDirectory(prefix='browser_extract_',dir=root) as temporary:
        staging=Path(temporary)
        with zipfile.ZipFile(archive) as z:
            infos=z.infolist()
            if len(infos)>5000 or sum(x.file_size for x in infos)>1024**3:raise RuntimeError('Pinned browser archive exceeds expected bounds.')
            for item in infos:
                path=PurePosixPath(item.filename)
                if path.is_absolute() or '..' in path.parts or '\\' in item.filename or stat.S_ISLNK(item.external_attr>>16):raise RuntimeError('Unexpected browser archive path.')
                z.extract(item,staging)
        binary=staging/'chrome-headless-shell-linux64/chrome-headless-shell'
        if not binary.is_file():raise RuntimeError('Exact mirrored headless shell is missing.')
        binary.chmod(0o755)
        for file in staging.rglob('chrome_crashpad_handler'):file.chmod(0o755)
        if target.exists():shutil.rmtree(target)
        shutil.move(str(staging),str(target))
    # Playwright validates OS libraries at launch. No validation bypass markers.
    (root/'browser_mirror_receipt.json').write_text(json.dumps({'version':BROWSER_VERSION,'revision':BROWSER_REVISION,
        'url':BROWSER_URL,'bytes':BROWSER_SIZE,'sha256':BROWSER_SHA256,'tls_verification_disabled':False},indent=2))
    print('[browser] exact official Chrome-for-Testing mirror installed: '+str(target),flush=True)


if __name__=='__main__':install_browser_mirror(sys.argv[1])
