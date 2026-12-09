"""Merge S2 framework diagrams 1-6 into three figures (S7 revision). Re-draws from s2/code with small text fixes,
adds panel letters, then stacks pages vertically (vector PDF via pypdf, PNG via Pillow)."""
import subprocess, sys, os, tempfile
from pypdf import PdfReader, PdfWriter, PageObject, Transformation
from PIL import Image
S2='/mnt/project-files/s2/code'; OUT='/mnt/project-files/s7/figures'; T=tempfile.mkdtemp()
src={}
for f in ('fig1_2.py','fig3_6.py'): src[f]=open(f'{S2}/{f}').read()
def letter(name,ymax,l):
    if name=='Fig6_process_flow': return f'ax.text(0.8, {ymax}-0.6, "{l}", fontsize=FS + 2, weight="bold", va="top")\nsave(fig, OUT, "{name}")'
    # add a 0.2 in strip on top for the panel letter so it cannot overlap the drawing
    return (f'_w,_h=fig.get_size_inches(); fig.set_size_inches(_w,_h+0.2); ax.set_position([0,0,1,_h/(_h+0.2)])\n'
            f'fig.text(0.004, 0.998, "{l}", fontsize=FS + 2, weight="bold", va="top")\nsave(fig, OUT, "{name}")')
fixes={'fig1_2.py':[('"B, RTT, e$_{bit}$"','"B, RTT"'),
  ('B, bandwidth; RTT, round-trip time; e$_{bit}$, network energy per bit;','B, bandwidth; RTT, round-trip time;'),
  ('save(fig, OUT, "Fig1_conceptual")',letter('Fig1_conceptual',50,'a')),
  ('save(fig, OUT, "Fig2_system_model")',letter('Fig2_system_model',56,'b'))],
 'fig3_6.py':[('options pruned to K ≈ 20–60 per request','options pruned to K = 20 per request'),
  ('"+ Idle share\\n+ network energy\\ne$_{bit}$ · bits"','"+ Idle share of\\nactive devices\\nE$_{idle}$"'),
  ('Each term carries a provenance label (reported, modelled or simulated); "\n        "equation numbers are added at S3.','Each term carries a provenance label (reported, modelled or simulated); "\n        "network transfer energy is outside the boundary.'),
  ('save(fig, OUT, "Fig3_taxonomy")',letter('Fig3_taxonomy',64,'a')),
  ('save(fig, OUT, "Fig4_architecture")',letter('Fig4_architecture',70,'b')),
  ('save(fig, OUT, "Fig6_process_flow")',letter('Fig6_process_flow',72,'c'))]}
for f,fx in fixes.items():
    s=src[f]
    for a,b in fx:
        assert s.count(a)>=1,(f,a); s=s.replace(a,b)
    p=f'{T}/{f}'; open(p,'w').write(s)
    subprocess.run([sys.executable,'-I',p,S2,T],check=True)
def stack(names,out):
    rs=[PdfReader(f'{T}/{n}.pdf').pages[0] for n in names]
    W=float(rs[0].mediabox.width); H=sum(float(p.mediabox.height) for p in rs)
    pg=PageObject.create_blank_page(width=W,height=H); y=H
    for p in rs:
        y-=float(p.mediabox.height); pg.merge_transformed_page(p,Transformation().translate(0,y))
    w=PdfWriter(); w.add_page(pg); w.write(f'{OUT}/{out}.pdf')
    ims=[Image.open(f'{T}/{n}.png').convert('RGB') for n in names]
    im=Image.new('RGB',(ims[0].width,sum(i.height for i in ims)),'white'); y=0
    for i in ims: im.paste(i,(0,y)); y+=i.height
    im.save(f'{OUT}/{out}.png',dpi=(300,300)); print(out,W/72,H/72)
stack(['Fig1_conceptual','Fig2_system_model'],'Fig1_concept_system')
stack(['Fig3_taxonomy','Fig4_architecture'],'Fig2_taxonomy_architecture')
stack(['Fig5_internal_working','Fig6_process_flow'],'Fig3_engines_process')
