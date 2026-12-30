"""Audit tracked and nonignored candidate files / 审核跟踪及未忽略候选文件。"""
import hashlib,json,re,subprocess
from pathlib import Path

def audit():
    files=sorted(set(filter(None,subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z']).decode().split('\0'))))
    bad=[]; inventory=[]
    forbidden={'.pcd','.bin','.bag','.pcap','.yuv','.mp4','.avi','.png','.jpg','.jpeg','.npy','.npz','.pt','.pth','.onnx','.pem','.key','.pfx'}
    for name in files:
        p=Path(name)
        if p.suffix.lower() in forbidden or name.startswith('outputs/') or p.name.startswith('.env'):
            bad.append([name,'raw/media/external'])
        if p.exists() and p.stat().st_size>10_000_000:bad.append([name,'large file'])
        if p.suffix in {'.py','.md','.ps1','.yaml','.json','.tex'} and p.exists():
            s=p.read_text(encoding='utf-8',errors='replace')
            if re.search(r'-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----',s):bad.append([name,'private key'])
            if re.search(r'\b(?:ghp_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9]{32,})\b',s):bad.append([name,'possible token'])
        if p.exists():
            data=p.read_bytes()
            if p.suffix.lower()=='.pdf' and (b'/EmbeddedFile' in data or b'/JavaScript' in data):bad.append([name,'active or embedded PDF content'])
            inventory.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    result=dict(candidate_files=len(files),issues=bad,scope='heuristic tracked and nonignored candidate audit; no complete secret guarantee',inventory=inventory)
    Path('outputs/delivery').mkdir(parents=True,exist_ok=True)
    Path('outputs/delivery/release_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='inventory'},indent=2))
    if bad:raise SystemExit(1)
if __name__=='__main__':audit()
