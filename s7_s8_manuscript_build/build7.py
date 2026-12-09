"""Build S7 manuscript: prune citation keys, number references by first citation (Nature style), write .md and refs CSV."""
import csv, re, sys
SRC='/mnt/project-files/s7/manuscript_S7_draft.md'; OUT='/mnt/project-files/s7/manuscript_S7.md'
LOG='/mnt/project-files/s1/S1_Reference_Verification_Log.csv'
DROP={'S1-02','S1-53','S1-10','S1-40','S1-45','S1-36','S1-37','S1-64','S1-65','S1-62','S1-67','S1-60','S1-54',
      'S1-74','S1-51','S1-38','S1-14','S1-50','S1-57','S1-70','S1-30','S1-34','X-AZURE','X-ROUTELLM','X-LGBM'}
X={
'X-ISO21031':('ISO/IEC 21031:2024. Information technology — Software Carbon Intensity (SCI) specification (International Organization for Standardization, 2024).','standard'),
'X-ISO30134':('ISO/IEC 30134-2:2026. Information technology — Data centres key performance indicators — Part 2: Power usage effectiveness (PUE), 2nd edn (International Organization for Standardization, 2026).','standard'),
'X-GHG':('World Resources Institute & World Business Council for Sustainable Development. GHG Protocol Scope 2 Guidance (WRI, 2015).','standard'),
'X-HYBRID':('Ding, D. et al. Hybrid LLM: cost-efficient and quality-aware query routing. In Proc. 12th International Conference on Learning Representations (ICLR, 2024).','conference'),
'X-MLE':('Chung, J.-W. et al. The ML.ENERGY Benchmark: toward automated inference energy measurement and optimization. In Advances in Neural Information Processing Systems (Datasets and Benchmarks Track) (2025). Preprint at https://arxiv.org/abs/2505.06371.','dataset record'),
'X-QWEN':('Qwen Team. Qwen2.5 technical report. Preprint at https://arxiv.org/abs/2412.15115 (2024).','exception (model report)'),
'X-SAKA':('Sakasegawa, H. An approximation formula L_q ≃ α·ρ^β/(1−ρ). Ann. Inst. Stat. Math. 29, 67–75 (1977).','journal'),
'X-LI2010':('Li, L., Chu, W., Langford, J. & Schapire, R. E. A contextual-bandit approach to personalized news article recommendation. In Proc. 19th International Conference on World Wide Web 661–670 (ACM, 2010).','conference'),
'X-AUER':('Auer, P., Cesa-Bianchi, N. & Fischer, P. Finite-time analysis of the multiarmed bandit problem. Mach. Learn. 47, 235–256 (2002).','journal'),
'X-PAGE':('Page, E. S. Continuous inspection schemes. Biometrika 41, 100–115 (1954).','journal'),
'X-OWID':('Ritchie, H., Rosado, P. & Roser, M. Energy production and consumption. Our World in Data, energy dataset https://github.com/owid/energy-data (accessed 8 December 2026).','dataset record'),
'X-BURST':('Wang, Y. et al. BurstGPT: a real-world workload dataset to optimize LLM serving systems. In Proc. 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining (2025). Preprint at https://arxiv.org/abs/2401.17644.','dataset record'),
'X-YU':('Yu et al. [Title and full author list to be verified at S8.] Preprint at https://arxiv.org/abs/2507.15553 (2025).','exception (preprint)'),
'X-DEB':('Deb, K., Pratap, A., Agarwal, S. & Meyarivan, T. A fast and elitist multiobjective genetic algorithm: NSGA-II. IEEE Trans. Evol. Comput. 6, 182–197 (2002).','journal'),
'X-HOLM':('Holm, S. A simple sequentially rejective multiple test procedure. Scand. J. Stat. 6, 65–70 (1979).','journal'),
'X-DEMSAR':('Demšar, J. Statistical comparisons of classifiers over multiple data sets. J. Mach. Learn. Res. 7, 1–30 (2006).','journal'),
}
log={r['Cand #']:r for r in csv.DictReader(open(LOG))}
txt=open(SRC).read()
# text fixes tied to pruning
fix=[('{X-HYBRID,X-ROUTELLM}','{X-HYBRID}'),('after Hybrid LLM and RouteLLM','after Hybrid LLM'),
     ('Hybrid LLM, RouteLLM {X-HYBRID}','Hybrid LLM {X-HYBRID}'),
     ('a gradient-boosted quantile model {X-LGBM}','a gradient-boosted quantile model (LightGBM)'),
     ('The Azure LLM inference traces {X-AZURE} provide','The Azure LLM inference traces provide'),
     ('and position papers call for routine energy reporting and environmentally sustainable practice','and commentators call for routine reporting of electricity use')]
for a,b in fix:
    if a not in txt: print('WARN fix not found:',a[:50])
    txt=txt.replace(a,b)
order=[];num={}
def repl(m):
    ks=[k.strip() for k in m.group(1).split(',')]
    ks=[k for k in ks if k not in DROP]
    if not ks: return ''
    for k in ks:
        if k not in num: order.append(k); num[k]=len(order)
    ns=sorted(num[k] for k in ks); out=[]; i=0
    while i<len(ns):
        j=i
        while j+1<len(ns) and ns[j+1]==ns[j]+1: j+=1
        out.append(f'{ns[i]}–{ns[j]}' if j-i>=2 else ','.join(map(str,ns[i:j+1]))); i=j+1
    return '^'+','.join(out)+'^'
body,refsplit=txt.split('{REFERENCES}')
body=re.sub(r' ?\{((?:S1|X)-[^}]*)\}',lambda m: repl(m),body)
body=body.replace(' ^','^')
refsplit=re.sub(r' ?\{((?:S1|X)-[^}]*)\}',lambda m: repl(m),refsplit)  # tables
lines=[];rows=[]
for k in order:
    if k in X: ref,kind=X[k]; status='added at S7; verify at S8'; doi=''
    else:
        r=log[k]; ref=r['Full reference (draft; formatted to Nature style at S8)']; kind=r['Type']; status=r['Bibliographic status']; doi=r['DOI']
    lines.append(f'{num[k]}. {ref}'); rows.append([num[k],k,kind,status,doi,ref])
out=body+'\n'.join(lines)+'\n'+refsplit
open(OUT,'w').write(out)
with open('/mnt/project-files/s7/references_S7.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['No','Key','Type','Bibliographic status','DOI','Reference (draft)']); w.writerows(rows)
conf=[k for k in order if 'conference' in (X[k][1] if k in X else log[k]['Type'])]
exc=[k for k in order if k in X and X[k][1] not in('journal','conference')]
print('refs',len(order),'conference',len(conf),conf,'exceptions',len(exc),exc)
