"""Bounded setup for the unchanged pinned Playwright/Chromium renderer.

Ubuntu HTTP sources are copied and upgraded to HTTPS only for one dependency
installation. Original system sources, suites, components, signing keys, TLS
checks, and the scientific renderer are not changed. Archive fallback cannot
stand in for a failed dependency installation.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import sys
import time
from urllib.parse import urlsplit, urlunsplit

VERSION = 'rl43d-browser-setup.v1'
PLAYWRIGHT_VERSION = '1.64.1'
BROWSER_VERSION = '156.0.8078.4'
BROWSER_REVISION = '1248'
DEPENDENCY_TIMEOUT = 300
DOWNLOAD_TIMEOUT = 180
MIRROR_TIMEOUT = 180
SMOKE_TIMEOUT = 30
LAUNCH_ARGS = ['--enable-webgl', '--ignore-gpu-blocklist', '--use-gl=angle',
    '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-dev-shm-usage', '--no-sandbox']


class BrowserSetupError(RuntimeError):
    pass


def _write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    temporary.replace(path)
    return path


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def _ubuntu_uri(value):
    parsed = urlsplit(value)
    host = (parsed.hostname or '').lower()
    official = host in {'archive.ubuntu.com', 'security.ubuntu.com', 'ports.ubuntu.com', 'old-releases.ubuntu.com'} or bool(re.fullmatch(r'[a-z]{2}\.archive\.ubuntu\.com', host))
    if not official or parsed.scheme.lower() not in {'http', 'https'}:
        return None
    if not (parsed.path.rstrip('/') in {'/ubuntu', '/ubuntu-ports'}):
        return None
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise BrowserSetupError('Unexpected authentication/query in an Ubuntu package-source URI.')
    if parsed.scheme.lower() == 'https':
        return value
    if parsed.port not in {None, 80}:
        raise BrowserSetupError('Unexpected Ubuntu HTTP repository port.')
    return urlunsplit(('https', host, parsed.path, '', ''))


def rewrite_sources(text, kind):
    """Select official Ubuntu entries in a scoped copy; preserve their fields."""
    result, active, changed = [], 0, 0
    if kind == '.list':
        for line in text.splitlines(True):
            match = re.match(r'^(\s*deb(?:-src)?\s+(?:\[[^\]\n]*\]\s+)?)(\S+)(.*)$', line.rstrip('\r\n'))
            if not match:
                continue
            uri = _ubuntu_uri(match[2])
            if uri is None:
                continue
            if re.search(r'\b(?:trusted|allow-insecure|allow-weak|allow-downgrade-to-insecure)\s*=\s*(?:yes|true|1)\b', match[1], re.I):
                raise BrowserSetupError('An Ubuntu source disables package verification; browser setup refuses it.')
            ending = line[len(line.rstrip('\r\n')):]
            result.append(match[1]+uri+match[3]+ending)
            active += 1; changed += uri != match[2]
    elif kind == '.sources':
        for block in re.split(r'\n[ \t]*\n', text):
            lines = block.splitlines(True)
            spans, fields = {}, {}
            key = None
            for index, line in enumerate(lines):
                found = re.match(r'^([A-Za-z][A-Za-z0-9-]*):\s*(.*)', line)
                if found:
                    key = found[1].lower()
                    if key in fields:
                        raise BrowserSetupError('Duplicate fields in a package-source stanza are ambiguous.')
                    spans[key] = [index, index+1]; fields[key] = found[2]
                elif line[:1] in {' ', '\t'} and key:
                    spans[key][1] = index+1; fields[key] += ' '+line.strip()
                elif line.strip() and not line.lstrip().startswith('#'):
                    key = None
            if 'uris' not in fields:
                continue
            selected = []
            for old in fields['uris'].split():
                new = _ubuntu_uri(old)
                if new is not None:
                    selected.append(new); changed += new != old
            if not selected:
                continue
            for key in ('trusted', 'allow-insecure', 'allow-weak', 'allow-downgrade-to-insecure'):
                if fields.get(key, '').strip().lower() in {'yes', 'true', '1'}:
                    raise BrowserSetupError('An Ubuntu source disables package verification; browser setup refuses it.')
            if fields.get('enabled', 'yes').strip().lower() not in {'no', 'false', '0'}:
                active += len(selected)
            start, stop = spans['uris']
            lines[start:stop] = ['URIs: '+' '.join(selected)+'\n']
            result.append(''.join(lines).rstrip('\n')+'\n\n')
    else:
        raise ValueError('Expected .list or .sources format.')
    return ''.join(result), {'active_ubuntu_uris': active, 'https_upgrades': changed}


def prepare_apt_environment(output_dir, *, apt_dir=Path('/etc/apt'), apt_get=None):
    """No writes to /etc; only this root install command sees the wrapper PATH."""
    if os.geteuid() != 0:
        raise BrowserSetupError('Browser dependency installation requires this Colab runtime\'s root environment.')
    output = Path(output_dir); scoped = output/'apt_scope'; parts = scoped/'sources.list.d'
    parts.mkdir(parents=True, exist_ok=True)
    for old in [*parts.glob('*.list'), *parts.glob('*.sources')]:
        old.unlink()
    apt_get = str(Path(apt_get or shutil.which('apt-get') or '').resolve())
    if not Path(apt_get).is_file():
        raise BrowserSetupError('APT package manager is unavailable.')
    files = [Path(apt_dir)/'sources.list'] + sorted((Path(apt_dir)/'sources.list.d').glob('*.list')) + sorted((Path(apt_dir)/'sources.list.d').glob('*.sources'))
    report, active = [], 0
    (scoped/'sources.list').write_text('')
    for original in files:
        if not original.is_file():
            continue
        transformed, counts = rewrite_sources(original.read_text(), original.suffix)
        active += counts['active_ubuntu_uris']
        target = scoped/'sources.list' if original == Path(apt_dir)/'sources.list' else parts/original.name
        if transformed:
            target.write_text(transformed)
        report.append({'name': original.name, 'original_sha256': _sha(original),
                       'scoped_sha256': hashlib.sha256(transformed.encode()).hexdigest(), **counts})
    if not active:
        raise BrowserSetupError('No active official Ubuntu package source was found; dependency installation was not attempted.')
    # -o options are final command-line overrides. APT_CONFIG alone is read
    # before system configuration and cannot reliably enforce these settings.
    options = [
        'Dir::Etc::sourcelist='+str(scoped/'sources.list'),
        'Dir::Etc::sourceparts='+str(parts),
        'Acquire::http::Timeout=15', 'Acquire::https::Timeout=15', 'Acquire::Retries=1',
        'Acquire::https::Verify-Peer=true', 'Acquire::https::Verify-Host=true',
        'Acquire::AllowInsecureRepositories=false', 'Acquire::AllowDowngradeToInsecureRepositories=false',
        'APT::Get::AllowUnauthenticated=false', 'APT::Update::Error-Mode=any', 'DPkg::Lock::Timeout=30',
    ]
    arguments = [item for option in options for item in ('-o', option)]
    wrapper_dir = scoped/'bin'; wrapper_dir.mkdir(exist_ok=True)
    invocation_log = scoped/'apt_invocations.jsonl'; invocation_log.write_text('')
    wrapper = wrapper_dir/'apt-get'
    wrapper.write_text('#!'+sys.executable+'\nimport json, os, sys\n'
        +'with open('+repr(str(invocation_log))+', "a") as out:\n'
        +'    out.write(json.dumps({"action": sys.argv[1] if len(sys.argv)>1 else "", "secure_scoped_options": True})+"\\n")\n'
        +'os.execv('+repr(apt_get)+', ['+repr(apt_get)+']+sys.argv[1:]+'+repr(arguments)+')\n')
    wrapper.chmod(0o755)
    _write(output/'apt_source_scope.json', {'schema': VERSION, 'files': report,
        'original_sources_modified': False, 'unrelated_repositories_used': False,
        'tls_and_signature_checks_required': True, 'apt_options': options})
    return {'PATH': str(wrapper_dir)+os.pathsep+os.environ.get('PATH', ''), 'DEBIAN_FRONTEND': 'noninteractive'}, invocation_log


def _verify_pins(source_dir):
    observed = importlib.metadata.version('playwright')
    if observed != PLAYWRIGHT_VERSION:
        raise BrowserSetupError('Expected pinned Playwright '+PLAYWRIGHT_VERSION+'; observed '+observed+'.')
    package = Path(importlib.util.find_spec('playwright').origin).parent
    manifest = json.loads((package/'driver/package/browsers.json').read_text())
    browser = next(item for item in manifest['browsers'] if item['name']=='chromium-headless-shell')
    if str(browser['revision']) != BROWSER_REVISION or browser['browserVersion'] != BROWSER_VERSION:
        raise BrowserSetupError('Installed Playwright browser descriptor differs from the pinned renderer.')
    spec = importlib.util.spec_from_file_location('_browser_setup_assets', Path(source_dir)/'v5_runtime_assets.py')
    assets = importlib.util.module_from_spec(spec); spec.loader.exec_module(assets)
    if assets.BROWSER_REVISION != BROWSER_REVISION or assets.BROWSER_VERSION != BROWSER_VERSION:
        raise BrowserSetupError('Original verified browser mirror identity differs from the pinned renderer.')
    return {'playwright_version': observed, 'browser_revision': BROWSER_REVISION,
            'browser_version': BROWSER_VERSION, 'mirror_sha256': assets.BROWSER_SHA256,
            'mirror_bytes': assets.BROWSER_SIZE}


def smoke_browser(source_dir, output_dir):
    pins = _verify_pins(source_dir)
    from playwright.sync_api import sync_playwright
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    screenshot = output/'browser_smoke.png'
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, timeout=15000, args=LAUNCH_ARGS)
        try:
            if browser.version != BROWSER_VERSION:
                raise BrowserSetupError('Launched browser version differs from the pinned renderer.')
            page = browser.new_page(viewport={'width': 160, 'height': 120}, device_scale_factor=1)
            page.set_content('<!doctype html><html><body style="margin:0;background:white"><canvas id="c" width="64" height="64"></canvas><div style="font:16px sans-serif">RL43D ready</div></body></html>', timeout=10000)
            pixels = page.evaluate('''() => {
                const canvas=document.getElementById('c');
                const gl=canvas.getContext('webgl2', {preserveDrawingBuffer:true}) || canvas.getContext('webgl', {preserveDrawingBuffer:true});
                if(!gl) throw new Error('WebGL context unavailable');
                gl.clearColor(0,1,0,1); gl.clear(gl.COLOR_BUFFER_BIT); gl.finish();
                const p=new Uint8Array(4); gl.readPixels(8,8,1,1,gl.RGBA,gl.UNSIGNED_BYTE,p);
                return Array.from(p);
            }''')
            if pixels != [0,255,0,255]:
                raise BrowserSetupError('Browser WebGL clear/readback failed.')
            page.screenshot(path=str(screenshot), timeout=15000)
        finally:
            browser.close()
    data = screenshot.read_bytes()
    if len(data)<100 or data[:8] != b'\x89PNG\r\n\x1a\n' or struct.unpack('>II', data[16:24]) != (160,120):
        raise BrowserSetupError('Browser screenshot was not a complete PNG at the requested dimensions.')
    return {'verified': True, **pins, 'webgl_pixel': pixels, 'screenshot_path': str(screenshot),
            'screenshot_sha256': hashlib.sha256(data).hexdigest(), 'real_browser_launched': True,
            'real_page_rendered': True, 'renderer_launch_args': LAUNCH_ARGS}


@contextmanager
def _environment(updates):
    previous = {key: os.environ.get(key) for key in updates}
    for key, value in updates.items():
        if value is None: os.environ.pop(key, None)
        else: os.environ[key] = value
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value


def _runner(source_dir, output_dir):
    sys.path.insert(0, str(source_dir))
    import v5_notebook_support as support
    def run(command, label, timeout, environment):
        print('[diagnostics] browser setup: '+label, flush=True)
        original_stop = support.stop_owned_process
        # This isolated setup process gives its owned child groups a shorter
        # cleanup grace than the notebook's outer supervisor. The public helper
        # is restored immediately; no embedded scientific source is modified.
        def stop_setup_child(process, grace_seconds=5):
            return original_stop(process, grace_seconds=min(5, grace_seconds))
        support.stop_owned_process = stop_setup_child
        try:
            with _environment(environment):
                return support.logged_command(command, output_dir, label,
                    timeout_seconds=timeout, required=False)
        finally:
            support.stop_owned_process = original_stop
    return run


def _probe(source_dir, output_dir, root, label, run):
    directory = Path(output_dir)/label; directory.mkdir(exist_ok=True)
    receipt = directory/'browser_smoke_status.json'; receipt.unlink(missing_ok=True)
    result = run([sys.executable, '-u', str(Path(__file__).resolve()), '--smoke',
        '--source-dir', str(source_dir), '--output-dir', str(directory)], label, SMOKE_TIMEOUT,
        {'PLAYWRIGHT_BROWSERS_PATH': str(root)})
    if result.get('returncode') or result.get('timed_out') or not receipt.is_file():
        return None
    value = json.loads(receipt.read_text())
    if value.get('verified') is not True or value.get('browser_version') != BROWSER_VERSION:
        return None
    return value


def prepare_browser(source_dir, output_dir, browser_root, *, run=None, apt_dir=Path('/etc/apt')):
    source_dir, output_dir, browser_root = map(lambda p: Path(p).resolve(), (source_dir, output_dir, browser_root))
    output_dir.mkdir(parents=True, exist_ok=True)
    pins = _verify_pins(source_dir)
    run = run or _runner(source_dir, output_dir)
    default = Path(os.environ.get('XDG_CACHE_HOME', str(Path.home()/'.cache')))/'ms-playwright'
    configured = os.environ.get('PLAYWRIGHT_BROWSERS_PATH')
    roots = []
    if configured and configured != '0': roots.append(Path(configured).expanduser().resolve())
    roots.extend([default.resolve(), browser_root])
    roots = list(dict.fromkeys(roots))
    def finish(proof, root, route, dependencies):
        value = {'schema': VERSION, **pins, **proof, 'browser_path': str(root),
            'reused_existing': route in {'existing_verified', 'existing_after_dependencies'},
            'dependency_install_attempted': dependencies, 'installation_route': route,
            'original_apt_sources_modified': False, 'dependency_attempts_maximum': 1}
        _write(output_dir/'browser_setup_status.json', value)
        print('[diagnostics] browser setup: verified pinned browser, WebGL pixels, and PNG screenshot.', flush=True)
        return value
    for index, root in enumerate(roots):
        proof = _probe(source_dir, output_dir, root, 'existing_browser_'+str(index), run)
        if proof: return finish(proof, root, 'existing_verified', False)
    env, invocations = prepare_apt_environment(output_dir, apt_dir=apt_dir)
    result = run([sys.executable, '-m', 'playwright', 'install-deps', 'chromium'],
                 'browser_dependencies_https', DEPENDENCY_TIMEOUT, env)
    if result.get('returncode') or result.get('timed_out'):
        raise BrowserSetupError('Chromium system dependencies failed within the bounded HTTPS attempt. No identical dependency retry or browser mirror fallback was started.')
    actions = [json.loads(line)['action'] for line in invocations.read_text().splitlines()]
    if actions != ['update', 'install']:
        raise BrowserSetupError('The dependency command did not verify both scoped APT operations.')
    # Existing exact binaries that previously lacked libraries need no download.
    for index, root in enumerate(roots):
        proof = _probe(source_dir, output_dir, root, 'after_dependencies_'+str(index), run)
        if proof: return finish(proof, root, 'existing_after_dependencies', True)
    browser_root.mkdir(parents=True, exist_ok=True)
    download_env = {'PLAYWRIGHT_BROWSERS_PATH': str(browser_root),
        'PLAYWRIGHT_DOWNLOAD_CONNECTION_TIMEOUT': '30000', 'PLAYWRIGHT_SKIP_BROWSER_GC': '1',
        'NODE_TLS_REJECT_UNAUTHORIZED': '1',
        'PLAYWRIGHT_DOWNLOAD_HOST': None, 'PLAYWRIGHT_CHROMIUM_DOWNLOAD_HOST': None}
    result = run([sys.executable, '-m', 'playwright', 'install', '--only-shell', 'chromium'],
                 'browser_official_download', DOWNLOAD_TIMEOUT, download_env)
    route = 'official_playwright_download'
    if result.get('returncode') or result.get('timed_out'):
        route = 'verified_original_mirror'
        result = run([sys.executable, '-u', str(source_dir/'v5_runtime_assets.py'), str(browser_root)],
                     'browser_verified_mirror', MIRROR_TIMEOUT, {})
        if result.get('returncode') or result.get('timed_out'):
            raise BrowserSetupError('Official browser download and the original pinned mirror did not complete.')
    proof = _probe(source_dir, output_dir, browser_root, 'final_browser_smoke', run)
    if not proof:
        raise BrowserSetupError('Pinned browser launch/WebGL/screenshot verification failed; rendering is not ready.')
    return finish(proof, browser_root, route, True)


def main():
    # The outer notebook supervisor sends SIGTERM to this helper. Convert it
    # into structured cancellation so logged_command can clean its separately
    # owned apt/browser process group before the outer SIGKILL grace expires.
    def canceled(signum, frame):
        raise KeyboardInterrupt('Browser setup canceled.')
    signal.signal(signal.SIGTERM, canceled)
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--browser-root')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    output = Path(args.output_dir)
    target = output/('browser_smoke_status.json' if args.smoke else 'browser_setup_status.json')
    try:
        if args.smoke:
            value = smoke_browser(args.source_dir, output)
            _write(target, value)
        else:
            if not args.browser_root: parser.error('--browser-root is required for setup')
            prepare_browser(args.source_dir, output, args.browser_root)
    except Exception as exc:
        sys.path.insert(0, args.source_dir)
        from v5_notebook_support import safe_text
        _write(target, {'schema': VERSION, 'verified': False, 'error_type': type(exc).__name__, 'message': safe_text(exc)})
        print('[diagnostics] browser setup failed: '+safe_text(exc), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
