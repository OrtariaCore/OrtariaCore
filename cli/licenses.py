#!/usr/bin/env python3
"""The libraries that ortariacore carries.   licenses.py list    a table      licenses.py texts   their whole texts, each one once
Stops when a licence is not one of those that we accept, or when a text is missing."""
import glob, hashlib, json, os, re, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
ours = os.path.join(os.path.dirname(here), 'licenses') + '/'
GOOD = ['MIT', 'Apache-2.0', 'BSD-2-Clause', 'BSD-3-Clause', 'ISC', 'Zlib', 'Unicode-3.0', 'CC0-1.0', '0BSD', 'BSL-1.0', 'Unlicense', 'MIT-0', 'Apache-2.0 WITH LLVM-exception']


def run(*a):
    return subprocess.run(a, cwd=here, check=True, capture_output=True, text=True).stdout


def accepted(x):
    """An SPDX sentence is true when what it asks can be met with GOOD."""
    for g in sorted(GOOD, key=len, reverse=True):
        x = re.sub(r'(?<![\w.-])' + re.escape(g) + r'(?![\w.-])', ' True ', x.replace('/', ' OR '))
    x = re.sub(r'(?<![\w.-])(?!(?:True|AND|OR)(?![\w.-]))[A-Za-z][\w.-]*', 'False', x.replace(' WITH ', '_WITH_'))
    return eval(x.replace('AND', 'and').replace('OR', 'or'), {'__builtins__': {}})


def texts(d):
    return sorted(f for f in glob.glob(d + '/*') + glob.glob(d + '/LICENSES/*') if os.path.isfile(f) and re.match(r'(?i)(licen[sc]e|copying|copyright|notice|unlicense)', os.path.basename(f)) and not f.endswith(('.rs', '.py')))


used = set()
for t in ('x86_64-unknown-linux-gnu', 'x86_64-pc-windows-gnu'):
    for line in run('cargo', 'tree', '--locked', '--target', t, '-e', 'normal', '--prefix', 'none', '-f', '{p}').splitlines():
        w = line.split()
        if len(w) >= 2 and '(/' not in line: used.add((w[0], w[1].lstrip('v')))
found = sorted((p['name'], p['version'], p['license'] or 'see ' + (p['license_file'] or '?'), os.path.dirname(p['manifest_path']), p.get('repository') or '', ', '.join(p['authors']))
               for p in json.loads(run('cargo', 'metadata', '--locked', '--format-version', '1'))['packages'] if (p['name'], p['version']) in used)
bad = [x[:3] for x in found if not accepted(x[2])]
if bad or len(found) != len(used): sys.exit(f'licences to read: {bad}, libraries not found: {used - {x[:2] for x in found}}')

if sys.argv[1:] == ['texts']:
    seen = {}
    def show(title, files):
        print(f'\n======== {title}\n')
        for f in files:
            s = open(f, encoding='utf-8', errors='replace').read().replace('\r', '').strip()
            k = hashlib.sha256(' '.join(s.split()).encode()).digest()
            if k in seen: print(f'{os.path.basename(f)}: the same text as for {seen[k]}, above.')
            else: seen[k] = title; print(s + '\n')
    show('The standard library of Rust ' + run('rustc', '--version').split()[1] + ' (MIT OR Apache-2.0, with Unicode-3.0). Copyright: The Rust Project Developers, https://thanks.rust-lang.org', [ours + n for n in ('MIT.txt', 'Apache-2.0.txt', 'LLVM-exception.txt', 'Unicode-3.0.txt')])
    show('The GNU C library, in the program for Linux (LGPL-2.1-or-later). Its sources: https://sourceware.org/glibc. Those of ortariacore, and the script that links it again with another one: https://github.com/OrtariaCore/OrtariaCore', [ours + 'LGPL-2.1.txt'])
    show('The start files of mingw-w64, in the program for Windows', [ours + 'mingw-w64.txt'])
    for name, version, kind, d, repo, who in found:
        f = texts(d)
        if f: show(f'{name} {version} ({kind})', f)
        else:                                                                # its authors give the name of the licence, not its text
            assert 'MIT' in kind or 'Apache-2.0' in kind, (name, kind)
            show(f'{name} {version} ({kind}) {repo} {who}'.strip(), [ours + ('MIT' if 'MIT' in kind else 'Apache-2.0') + '.txt'])
elif sys.argv[1:] == ['list']:
    print('# What ortariacore is made with\n\nWritten by `cli/licenses.py list`. The whole texts are in LICENSES.txt, in each archive.\n\n| Name | Version | Licence |\n|---|---|---|')
    for name, version, kind, *_ in found: print(f'| {name} | {version} | {kind} |')
    print('| The standard library of Rust | | MIT OR Apache-2.0, with Unicode-3.0 |\n| The GNU C library (Linux) | | LGPL-2.1-or-later |\n| The start files of mingw-w64 (Windows) | | public domain and permissive: licenses/mingw-w64.txt |')
else: sys.exit(__doc__)
