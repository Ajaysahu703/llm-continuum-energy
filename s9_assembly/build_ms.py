"""Assemble final manuscript .docx (R8 format) + PDF, and SI .docx + PDF."""
import re, subprocess, os, sys
from PIL import Image
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
P='/mnt/project-files'; S9=f'{P}/s9'; os.makedirs(f'{S9}/final',exist_ok=True); os.makedirs('/tmp/s9img',exist_ok=True)
def refdoc(path, size):
    subprocess.run(f'pandoc -o {path} --print-default-data-file reference.docx',shell=True,check=True)
    d=Document(path)
    for st in d.styles:
        try:
            if st.type==1 or st.type==3:
                st.font.name='Times New Roman'; st.element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman') if st.element.rPr is not None and st.element.rPr.rFonts is not None else None
        except Exception: pass
    for nm in ['Normal','Body Text','First Paragraph','Compact','Abstract','Title','Author','Heading 1','Heading 2','Heading 3','Caption','Table Caption','Image Caption']:
        try:
            st=d.styles[nm]; st.font.name='Times New Roman'; st.font.color.rgb=RGBColor(0,0,0)
            if nm in('Normal','Body Text','First Paragraph','Compact','Abstract','Author','Caption','Table Caption','Image Caption'): st.font.size=Pt(size)
            pf=st.paragraph_format; pf.line_spacing=1.5; pf.alignment=WD_ALIGN_PARAGRAPH.LEFT
        except KeyError: pass
    for nm,sz in [('Title',14),('Heading 1',13),('Heading 2',12),('Heading 3',11)]:
        try: d.styles[nm].font.size=Pt(sz); d.styles[nm].font.bold=True
        except KeyError: pass
    s=d.sections[0]; s.page_width=Cm(21.0); s.page_height=Cm(29.7)
    for m in ('left_margin','right_margin','top_margin','bottom_margin'): setattr(s,m,Cm(2.5))
    d.save(path)
def finish(path, lines=True, author='Ajay Sahu', title='', landscape=False):
    d=Document(path)
    from docx.enum.section import WD_ORIENT
    for s in d.sections:
        if landscape: s.orientation=WD_ORIENT.LANDSCAPE; s.page_width=Cm(29.7); s.page_height=Cm(21.0)
        else: s.page_width=Cm(21.0); s.page_height=Cm(29.7)
        for m in ('left_margin','right_margin','top_margin','bottom_margin'): setattr(s,m,Cm(2.5))
        sp=s._sectPr
        if lines:
            ln=OxmlElement('w:lnNumType'); ln.set(qn('w:countBy'),'1'); ln.set(qn('w:restart'),'continuous'); ln.set(qn('w:distance'),'360'); sp.append(ln)
        p=s.footer.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        r=p.add_run(); f1=OxmlElement('w:fldChar'); f1.set(qn('w:fldCharType'),'begin'); it=OxmlElement('w:instrText'); it.text='PAGE'
        f2=OxmlElement('w:fldChar'); f2.set(qn('w:fldCharType'),'end'); r._r.append(f1); r._r.append(it); r._r.append(f2)
    for para in d.paragraphs:
        if para.style.name.lower().startswith(('heading','title')):
            for r in para.runs: r.font.color.rgb=RGBColor(0,0,0); r.font.name='Times New Roman'
    for t in d.tables:
        t.style=d.styles['Table'] if 'Table' in [s.name for s in d.styles] else t.style
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.line_spacing=1.0
                    for r in p.runs: r.font.size=Pt(8)
        tbl=t._tbl; pr=tbl.tblPr; b=OxmlElement('w:tblBorders')
        for e in ('top','bottom','insideH'):
            el=OxmlElement(f'w:{e}'); el.set(qn('w:val'),'single'); el.set(qn('w:sz'),'4'); b.append(el)
        pr.append(b)
        for old in pr.findall(qn('w:tblW')): pr.remove(old)
        tw=OxmlElement('w:tblW'); tw.set(qn('w:type'),'pct'); tw.set(qn('w:w'),'5000'); pr.append(tw)
        # column widths proportional to content length (sqrt-damped), filling the text width
        total=(24.7 if landscape else 16.0)*567
        ncol=len(t.columns); L=[0]*ncol
        for row in t.rows:
            for j,c in enumerate(row.cells[:ncol]): L[j]=max(L[j],min(len(c.text),120))
        wts=[max(10,x)**0.6 for x in L]; ws=[int(total*w/sum(wts)) for w in wts]
        grid=tbl.tblGrid
        for j,gc in enumerate(grid.findall(qn('w:gridCol'))): gc.set(qn('w:w'),str(ws[j]))
        for row in t.rows:
            for j,c in enumerate(row.cells[:ncol]):
                tcPr=c._tc.get_or_add_tcPr()
                for o in tcPr.findall(qn('w:tcW')): tcPr.remove(o)
                w_=OxmlElement('w:tcW'); w_.set(qn('w:type'),'dxa'); w_.set(qn('w:w'),str(ws[j])); tcPr.append(w_)
    cp=d.core_properties; cp.author=author; cp.last_modified_by=author; cp.title=title; cp.comments=''; cp.keywords='green computing; large language models; edge–fog–cloud continuum'
    d.save(path)
def pdf(path):
    subprocess.run(['soffice','--headless','--convert-to','pdf','--outdir',os.path.dirname(path),path],check=True,capture_output=True)
# ---------- manuscript ----------
t=open(f'{P}/s8/manuscript_S8.md').read()
t=re.sub(r'^---\n.*?\n---\n','',t,flags=re.S)
TITLE=re.search(r'^# (.+)$',t,flags=re.M).group(1)
t=re.sub(r'\\tag\{(\d+)\}',r'\\qquad (\1)',t)
t=t.replace('argmin_{0≤d≤D_max}','argmin over 0 ≤ d ≤ D~max~').replace('argmin_{0≤d≤D_max}','argmin over 0 ≤ d ≤ D~max~')
def subs(block):
    if block.startswith('$$'): return block
    out=[]
    for line in block.split('\n'):
        if 'http' in line or '.csv' in line or line.startswith('!['): out.append(line); continue
        line=re.sub(r'([A-Za-zα-ωΑ-ΩÀ-ž][\u0300-\u036f]?)_\{([^}\s]+)\}', r'\1~\2~', line)
        line=re.sub(r'([A-Za-zα-ωΑ-ΩÀ-ž][\u0300-\u036f]?)_([A-Za-z0-9]+)', r'\1~\2~', line)
        line=re.sub(r'([a-z])\*_([a-z])', r'\1\\*~\2~', line)
        out.append(line)
    return '\n'.join(out)
parts=re.split(r'(\$\$.*?\$\$)',t,flags=re.S)
t=''.join(subs(x) for x in parts)
figs=['Fig1_concept_system','Fig2_taxonomy_architecture','Fig3_engines_process','Fig4','Fig5','Fig6','Fig7']
for i,f in enumerate(figs,1):
    im=Image.open(f'{P}/s7/figures/{f}.png').convert('RGB'); w=1600; im=im.resize((w,int(im.height*w/im.width)),Image.LANCZOS)
    im.save(f'/tmp/s9img/Figure{i}.jpg',quality=88,dpi=(240,240))
head,rest=t.split('## References',1)
paras=head.split('\n\n'); done=set(); out=[]
for p in paras:
    out.append(p)
    for n in re.findall(r'Fig\. (\d)',p):
        n=int(n)
        if n not in done and not p.startswith('#'):
            done.add(n); out.append(f'![](/tmp/s9img/Figure{n}.jpg){{width=16cm}}\n\n**Figure {n}.** (Legend after the references.)')
t='\n\n'.join(out)+'\n\n## References'+rest
open('/tmp/s9_ms.md','w').write(t)
refdoc('/tmp/ref11.docx',11)
MS=f'{S9}/final/Sahu_Upadhayaya_manuscript.docx'
subprocess.run(['pandoc','/tmp/s9_ms.md','--reference-doc=/tmp/ref11.docx','-o',MS],check=True)
finish(MS,title=TITLE); pdf(MS)
# ---------- SI ----------
refdoc('/tmp/ref9.docx',9.5)
SI=f'{S9}/final/Supplementary_Information.docx'
sit=open(f'{S9}/si/Supplementary_Information.md').read(); open('/tmp/si.md','w').write(''.join(subs(x) for x in re.split(r'(\$\$.*?\$\$)',sit,flags=re.S)))
subprocess.run(['pandoc','/tmp/si.md','--reference-doc=/tmp/ref9.docx','-o',SI],check=True)
finish(SI,lines=False,title='Supplementary Information: '+TITLE,landscape=True); pdf(SI)
print('ok', os.path.getsize(MS)//1024,'KB docx')
