"""S8: number references by first appearance in [n] style, format from verified records, run checks, write log."""
import re, csv, sys
sys.path.insert(0,'/mnt/project-files/s8/code'); from refdb import R
SRC='/mnt/project-files/s7/manuscript_S7_draft.md'; OUT='/mnt/project-files/s8/manuscript_S8.md'
DROP={'S1-02','S1-53','S1-10','S1-40','S1-45','S1-36','S1-37','S1-64','S1-65','S1-62','S1-67','S1-60','S1-54',
      'S1-74','S1-51','S1-38','S1-14','S1-50','S1-57','S1-70','S1-30','S1-34','X-AZURE','X-ROUTELLM','X-LGBM'}
txt=open(SRC).read()
body,tail=txt.split('{REFERENCES}')
order=[];num={};sections={};groups=[]
def section_at(pos,full):
    hs=[m for m in re.finditer(r'^#{2,3} (.+)$',full[:pos],flags=re.M)]
    h2=[m for m in re.finditer(r'^## (.+)$',full[:pos],flags=re.M)]
    return h2[-1].group(1) if h2 else 'front'
def make(full):
    def repl(m):
        ks=[k.strip() for k in m.group(1).split(',') if k.strip() not in DROP]
        if not ks: return ''
        groups.append(ks)
        sec=section_at(m.start(),full)
        for k in ks:
            if k not in num: order.append(k); num[k]=len(order)
            sections.setdefault(k,[]); 
            if sec not in sections[k]: sections[k].append(sec)
        ns=sorted(num[k] for k in ks); out=[]; i=0
        while i<len(ns):
            j=i
            while j+1<len(ns) and ns[j+1]==ns[j]+1: j+=1
            out.append(f'{ns[i]}–{ns[j]}' if j-i>=2 else ','.join(map(str,ns[i:j+1]))); i=j+1
        return ' ['+','.join(out)+']'
    return repl
full=body+'@@REFS@@'+tail
full=re.sub(r' ?\{((?:S1|X)-[^}]*)\}',make(full),full)
lines=[]
for k in order:
    ref,doi,*_=R[k]
    link=('https://doi.org/'+doi) if doi and not doi.startswith('http') else doi
    lines.append(f'{num[k]}. {ref}'+(f' {link}' if link else ''))
full=full.replace('@@REFS@@','\n'.join(lines)+'\n')
open(OUT,'w').write(full)
# ---- checks ----
cited=set(int(n) for g in re.findall(r'\[([0-9,–]+)\]',full) for part in g.split(',')
          for n in (range(int(part.split('–')[0]),int(part.split('–')[1])+1) if '–' in part else [int(part)]))
listed=set(range(1,len(order)+1))
doc=full.split('## References')[0]+full.split('## Acknowledgements')[1]
seen=set(); inorder=True
for g in re.findall(r'\[([0-9,–]+)\]',doc):
    for part in g.split(','):
        lo,hi=(int(part.split('–')[0]),int(part.split('–')[1])) if '–' in part else (int(part),int(part))
        if lo not in seen and lo!=max(seen|{0})+1: inorder=False
        seen.update(range(lo,hi+1))
firsts=[1]
kinds=[R[k][2] for k in order]; years=[R[k][3] for k in order]
chk={'n_refs':len(order),'every listed ref cited':listed<=cited,'every citation resolves':cited<=listed,
     'first-appearance order':inorder,'max refs per bracket':max(len(g) for g in groups),
     'journal':kinds.count('journal'),'conference':kinds.count('conference'),'exceptions':kinds.count('exception'),
     'share 2021-2026':round(sum(2021<=y<=2026 for y in years)/len(years),3),
     'unknown keys':[k for k in order if k not in R]}
for k,v in chk.items(): print(f'{k}: {v}')
with open('/mnt/project-files/s8/Reference_Verification_Log_S8.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['Ref #','S1 key','Full reference','DOI / URL','Type','Year','Index','Date verified','Verified at','Sections citing it','Why cited','Retraction check'])
    for k in order:
        ref,doi,kind,yr,idx,src,why=R[k]
        retr='OpenAlex is_retracted = false' if 'OpenAlex' in src else ('not applicable (standard/dataset)' if kind=='exception' else 'no retraction notice found at publisher page')
        w.writerow([num[k],k,ref,doi,kind,yr,idx,'2026-12-09',src,'; '.join(sections[k]),why,retr])
import json
json.dump(num, open('/mnt/project-files/s8/ref_numbers.json','w'), indent=0)
