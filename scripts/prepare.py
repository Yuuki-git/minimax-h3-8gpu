"""Prepare a private environment from public source and organizer vendor packages."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import shutil
import tarfile
import tempfile
import zipfile
import sys
import urllib.request

ENTRY = Path(__file__).resolve().parents[1]


def file_sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def git_output(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def export_source(repo, commit, target, submodules):
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryFile(dir=target.parent) as contents:
        subprocess.run(['git', '-C', str(repo), 'archive', '--format=tar', commit],
                       stdout=contents, check=True)
        contents.seek(0)
        with tarfile.open(fileobj=contents, mode='r:') as archive:
            archive.extractall(target, filter='data')
    if not submodules:
        return
    entries = git_output(repo, 'ls-tree', '-r', '-z', commit, '--', *submodules)
    for entry in entries.split('\0'):
        if not entry.startswith('160000 commit '):
            continue
        gitlink, path = entry.split('\t', 1)
        relative = Path(path)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Invalid submodule path: {path}')
        dependency = repo / relative
        locked = gitlink.split()[2]
        if not dependency.is_dir() or git_output(dependency, 'rev-parse', '--verify', locked + '^{commit}') != locked:
            raise ValueError(f'Offline submodule {dependency} must contain {locked}')
        directory = target / relative
        directory.parent.mkdir(parents=True, exist_ok=True)
        export_source(dependency, locked, directory, ('.',))


def prepare_source(root, name, item, submodules, offline):
    if offline is None:
        fetch(root, name, item, submodules)
        return
    repo = offline / 'src' / name
    revision = item['commit']
    if not repo.is_dir():
        raise FileNotFoundError(f'Missing offline Git source: {repo} ({revision})')
    commit = git_output(repo, 'rev-parse', '--verify', revision + '^{commit}')
    target = root / name
    if target.exists():
        receipt = target / '.offline-commit'
        if not receipt.is_file() or receipt.read_text().strip() != commit:
            raise ValueError(f'{target} does not contain the locked offline source {commit}')
    else:
        snapshot = Path(tempfile.mkdtemp(prefix=f'.{name}-', dir=root)).resolve()
        if not snapshot.is_relative_to(root.resolve()):
            raise ValueError(f'Source staging directory escaped its root: {snapshot}')
        try:
            export_source(repo, commit, snapshot, submodules)
            (snapshot / '.offline-commit').write_text(commit + '\n', encoding='ascii')
            snapshot.rename(target)
        finally:
            if snapshot.exists():
                shutil.rmtree(snapshot)
    print(f'SOURCE={name} {commit}', flush=True)


def fetch(root, name, item, submodules=()):
    target = root / name
    if not target.exists():
        subprocess.run(['git', 'init', '-q', str(target)], check=True)
        subprocess.run(['git', '-C', str(target), 'remote', 'add', 'origin', item['url']], check=True)
        subprocess.run(['git', '-C', str(target), 'fetch', '--depth', '1', 'origin', item['commit']], check=True)
        subprocess.run(['git', '-c', 'core.autocrlf=false', '-C', str(target), 'checkout', '--detach', 'FETCH_HEAD'], check=True)
    actual = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
    if len(item['commit']) == 40 and actual != item['commit']:
        raise ValueError(f'Unexpected {name} commit: {actual}')
    if submodules:
        subprocess.run(['git', '-C', str(target), 'submodule', 'update', '--init', '--recursive',
                        '--depth', '1', '--jobs', '8', '--', *submodules], check=True)
    print(f'SOURCE={name} {actual}', flush=True)


def prepare_archive(url, target, expected, offline_archive=None):
    if target.exists():
        if file_sha256(target) != expected:
            raise ValueError(f'Archive SHA256 differs: {target.name}')
        return
    with tempfile.NamedTemporaryFile(prefix=f'.{target.name}-', dir=target.parent, delete=False) as staged:
        candidate = Path(staged.name)
    try:
        if offline_archive is not None:
            shutil.copyfile(offline_archive, candidate)
        else:
            with urllib.request.urlopen(url, timeout=120) as source, candidate.open('wb') as out:
                shutil.copyfileobj(source, out)
        if file_sha256(candidate) != expected:
            raise ValueError(f'Archive SHA256 differs: {target.name}')
        candidate.replace(target)
    finally:
        candidate.unlink(missing_ok=True)


def verify_wheels(offline):
    wheelhouse = offline / 'wheels'
    expected = json.loads((offline / 'wheel-sha256.json').read_bytes())
    actual = {path.name: file_sha256(path) for path in sorted(wheelhouse.glob('*.whl'))}
    if not actual or actual != expected:
        raise ValueError(f'Wheelhouse SHA256 manifest differs: {wheelhouse}')
    return wheelhouse, actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', type=Path, help='Use prepared Git sources and verified offline wheels and archives')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        raise ValueError('Use organizer Python 3.11, optionally through SS5_VENDOR_PYTHON')
    work = Path(os.environ['SS5_OPT_WORK']).resolve(strict=True)
    offline = args.offline.resolve(strict=True) if args.offline is not None else None
    pip_options = []
    wheels_used = {}
    if offline is not None:
        if (offline / 'src').resolve() == (work / 'src').resolve():
            raise ValueError('Use a separate work directory for the offline build')
        wheelhouse, wheels_used = verify_wheels(offline)
        os.environ.update(PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
                          PIP_CONFIG_FILE=os.devnull, GIT_ALLOW_PROTOCOL='file',
                          GIT_NO_LAZY_FETCH='1')
        pip_options = ['--no-index', '--find-links', str(wheelhouse), '--only-binary', ':all:']
    allow_no_fa = os.environ.get('SS5_ALLOW_MISSING_FLASH_ATTN') == '1'
    expected_vendor = {'torch': '2.9.0+das.opt1.dtk2604', 'triton': '3.5.1+das.opt1.dtk2604.torch290'}
    vendor = {name: metadata.version(name) for name in expected_vendor}
    try:
        vendor['flash-attn'] = metadata.version('flash-attn')
        expected_vendor['flash-attn'] = '2.6.1+das.opt1.dtk2604.torch290'
    except metadata.PackageNotFoundError:
        if not allow_no_fa:
            raise
    if vendor != expected_vendor:
        raise ValueError(f'Use the organizer gfx936 vendor environment: {vendor}')
    sites = [p for p in sys.path if p and ('site-packages' in p or 'dist-packages' in p)]
    extensions = [p for root in sites for p in Path(root).glob('flash_attn_2_cuda*.so')]
    if extensions:
        os.environ['FA_SO_PATH'] = str(extensions[0].resolve())
    elif not allow_no_fa:
        raise ValueError('The organizer vendor FlashAttention extension must be available')
    runtime = work / 'venv'
    if not runtime.exists():
        subprocess.run([sys.executable, '-B', '-m', 'venv', str(runtime)], check=True)
    python = str(runtime / 'bin/python')
    site = Path(subprocess.check_output([python, '-B', '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip())
    (site / 'organizer_readonly.pth').write_text('\n'.join(sites) + '\n')
    constraints = work / 'vendor-constraints.txt'
    constraints.write_text(''.join(f'{name}=={version}\n' for name, version in vendor.items()))
    subprocess.run([python, '-B', '-m', 'pip', 'install', *pip_options, '--constraint', str(constraints),
                    '--requirement', str(ENTRY / 'requirements.txt')], check=True)
    sources = work / 'src'
    sources.mkdir(exist_ok=True)
    lock = json.loads((ENTRY / 'source-lock.json').read_bytes())
    modules = {'InfiniCore': ('third_party/spdlog', 'submodules/InfiniRT', 'submodules/InfiniOps', 'submodules/InfiniCCL'),
               'InfiniLM': ('third_party/spdlog', 'third_party/json')}
    for name, item in lock['sources'].items():
        prepare_source(sources, name, item, modules.get(name, ()), offline)
        for relative, expected in item.get('files', {}).items():
            if file_sha256(sources / name / relative) != expected:
                raise ValueError(f'Source SHA256 differs: {name}/{relative}')
    prepare_source(sources, 'xmake', {'url': 'https://github.com/xmake-io/xmake.git',
                                       'commit': lock['build_dependencies']['xmake_commit']}, ('.',), offline)
    prepare_source(sources, 'xmake-repo', {'url': 'https://github.com/xmake-io/xmake-repo.git',
                                            'commit': lock['build_dependencies']['xmake_repo_commit']}, (), offline)
    # Compile torchvision against the preserved vendor Torch if the image lacks it.
    probe = subprocess.run([python, '-B', '-c', 'import torchvision; assert torchvision.__version__.startswith("0.24.0")'])
    if probe.returncode:
        prepare_source(sources, 'torchvision', {'url': 'https://github.com/pytorch/vision.git', 'commit': 'v0.24.0'},
                       (), offline)
        subprocess.run([python, '-B', '-m', 'pip', 'install', '--no-deps', '--no-build-isolation',
                        str(sources / 'torchvision')], check=True)
    deps = work / 'deps/xmake-pkgs'
    deps.mkdir(parents=True, exist_ok=True)
    for url, name, sha in (
        ('https://github.com/boostorg/boost/releases/download/boost-1.92.0/boost-1.92.0-cmake.tar.gz',
         'boost-1.92.0.tar.gz', 'f51707c27359a0df0cac1beada86de31bb5eed5e8285592dadec384df99c2984'),
        ('https://github.com/pybind/pybind11/archive/refs/tags/v3.1.0.zip',
         'pybind11-v3.1.0.zip', 'affea1ada7b39fe1d835559fcb78800c7927d514bd480ed01b71b88205a5e536'),
    ):
        prepare_archive(url, deps / name, sha, offline / 'xmake-pkgs' / name if offline is not None else None)
    wheels = work / 'sources'
    wheels.mkdir(exist_ok=True)
    numpy = lock['build_dependencies']
    wheel = numpy['numpy_wheel']
    if offline is not None:
        prepare_archive(None, wheels / wheel, numpy['numpy_sha256'], wheelhouse / wheel)
    else:
        with urllib.request.urlopen('https://pypi.org/pypi/numpy/1.26.4/json', timeout=60) as response:
            data = json.load(response)
        item, = [x for x in data['urls'] if x['filename'] == wheel]
        prepare_archive(item['url'], wheels / wheel, numpy['numpy_sha256'])
    (work / 'source-lock.json').write_bytes((ENTRY / 'source-lock.json').read_bytes())
    subprocess.run([python, '-B', str(Path(__file__).resolve()), '--codegen'], check=True)
    (work / 'environment.json').write_text(json.dumps({
        'vendor_python': sys.executable, 'vendor': vendor,
        'offline_inputs': str(offline) if offline is not None else None, 'wheel_sha256': wheels_used,
    }, indent=2) + '\n')


def prepare_codegen():
    work = Path(os.environ['SS5_OPT_WORK']).resolve(strict=True)
    lock = json.loads((work / 'source-lock.json').read_bytes())
    source = work / 'src/ninetoothed-ss5'
    venv = work / 'codegen-venv'
    baseline = {'python': sys.version, 'executable': sys.executable,
                'site_paths': [p for p in sys.path if p and ('site-packages' in p or 'dist-packages' in p)]}
    (work / 'baseline-python.json').write_text(json.dumps(baseline, indent=2) + '\n')
    if not venv.exists():
        subprocess.run([sys.executable, '-B', '-m', 'venv', '--without-pip', str(venv)], check=True)
    python = venv / 'bin/python'
    site = Path(subprocess.check_output([str(python), '-B', '-c',
        'import sysconfig;print(sysconfig.get_path("purelib"))'], text=True).strip())
    if not site.resolve().is_relative_to(work):
        raise ValueError('Build environment escaped workspace')
    (site / 'ss5_baseline_readonly.pth').write_text('\n'.join(baseline['site_paths']) + '\n')
    shutil.copytree(source / 'ninetoothed', site / 'ninetoothed', dirs_exist_ok=True)
    metadata = site / 'ninetoothed-0.26.0+ss5.2.dist-info'
    metadata.mkdir(exist_ok=True)
    (metadata / 'METADATA').write_text('Metadata-Version: 2.4\nName: ninetoothed\nVersion: 0.26.0+ss5.2\n'
        'Requires-Python: >=3.10\nRequires-Dist: numpy>=1.26.4\nRequires-Dist: sympy>=1.13.0\nRequires-Dist: triton>=3.0.0\n')
    (metadata / 'INSTALLER').write_text('ss5-locked-source-overlay\n')
    wheel = work / 'sources' / lock['build_dependencies']['numpy_wheel']
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != lock['build_dependencies']['numpy_sha256']:
        raise ValueError('NumPy wheel SHA256 differs')
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.namelist():
            if member.endswith('/'):
                continue
            target = (site / member).resolve()
            if not target.is_relative_to(site.resolve()):
                raise ValueError('Invalid wheel path')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
    print(f'CODEGEN_PYTHON={python}')

if __name__ == '__main__':
    if '--codegen' in sys.argv:
        prepare_codegen()
    else:
        main()
