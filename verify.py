#!/usr/bin/env python3
"""Run a fresh single-file Lean audit; no SAP proof cache is used."""
import collections, hashlib, json, pathlib, re, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'verification-manifest.json').read_text())
source=root/'SAP.lean'
assert hashlib.sha256(source.read_bytes()).hexdigest()==manifest['sha256'], 'Source differs from the consolidated publication manifest'
expected=manifest['expected_reports']
assert len(expected)==len(set(expected))==1999
ALLOWED={'propext','Classical.choice','Quot.sound'}
REPORT=re.compile(r"^'([^']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)\s*$",re.M)
DIAGNOSTIC=re.compile(r'(?im)(?:^|:\s*)(?:error|warning)(?:\([^\n]*?\))?:')
def inspect(out,expected):
    rows=REPORT.findall(out); counts=collections.Counter(n for n,_ in rows); wanted=set(expected)
    bad={n:sorted(set(a.strip() for a in deps.split(',') if a.strip())-ALLOWED) for n,deps in rows}; bad={n:v for n,v in bad.items() if v}
    result={'expected':len(wanted),'reports':len(counts),'accepted':len((wanted&set(counts))-set(bad)-{n for n,c in counts.items() if c!=1}), 'missing':sorted(wanted-set(counts)), 'unexpected':sorted(set(counts)-wanted),'duplicates':{n:c for n,c in counts.items() if c!=1},'forbidden':bad,'diagnostics':bool(DIAGNOSTIC.search(out))}
    return result
def green(r): return r['accepted']==r['expected'] and not any(r[k] for k in ('missing','unexpected','duplicates','forbidden','diagnostics')) and r['exit']==0
with (root/'sap-consolidated-verification.log').open('w',encoding='utf-8') as log:
    proc=subprocess.Popen(['lake','env','lean','-DmaxErrors=1000','SAP.lean'],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    for line in proc.stdout:
        log.write(line); log.flush(); print(line,end='',flush=True)
    rc=proc.wait()
r=inspect((root/'sap-consolidated-verification.log').read_text(),expected)
r['exit']=rc
r['green']=green(r)
(root/'sap-consolidated-result.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))
print(f"Accepted: {r['accepted']} / {r['expected']}; mode=single-file; green={r['green']}")
sys.exit(0 if r['green'] else 1)
