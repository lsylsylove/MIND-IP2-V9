"""Relocate the extracted release before rebuilding caches and selections."""
from pathlib import Path
import argparse
p=argparse.ArgumentParser()
p.add_argument('--storage',type=Path,required=True)
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
storage=a.storage.expanduser().resolve()
changes=[]
for f in list((root/'scripts').glob('*'))+list(root.glob('config*.yaml'))+list((root/'outputs').rglob('*.yaml')):
    if f.suffix not in ('.py','.sh','.yaml') or f.name==Path(__file__).name:continue
    text=f.read_text()
    new=text.replace('/opt/mind-ip2-storage',str(storage)).replace('/opt/mind-ip2-project',str(root))
    if text!=new:f.write_text(new);changes.append(str(f.relative_to(root)))
storage.mkdir(parents=True,exist_ok=True)
print('Relocated',len(changes),'files. Rebuild selection/export hashes after relocation.')
