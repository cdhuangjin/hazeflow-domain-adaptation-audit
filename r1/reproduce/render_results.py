from pathlib import Path
import json, argparse
r=Path(__file__).resolve().parent
cli=argparse.ArgumentParser()
cli.add_argument('--results-dir',type=Path,default=r/'experiments')
cli.add_argument('--output',type=Path,default=r/'manuscript_src/new_tables.tex')
args=cli.parse_args()
def get(n):return json.loads((args.results_dir/(n+'_summary.json')).read_text())['results']
def v(m,k,sd=None):
    d={'ssim':4,'brisque':2}.get(k,3)
    return f'{m[k]:.{d}f}'+('' if sd is None else r'$\pm$'+f'{sd[k]:.{d}f}')
def table(name,cap,cols,rows):
    return '\n'.join([r'\begin{table}[H]\centering\revisioncolour\small\singlespacing',r'\caption{\rev{'+cap+r'}}\label{tab:'+name+'}',r'\begin{tabular}{l'+'c'*(len(cols)-1)+r'}\toprule',' & '.join(cols)+r'\\\midrule',*[' & '.join(row)+r'\\' for row in rows],r'\bottomrule\end{tabular}\end{table}'])
def quality(m,sd):return [v(m,k,sd) for k in ('fade','brisque','saturation')]
names={'val':'NH20 validation','test':'NH20 test','nh21':'NH21','rtts':'RTTS'}
a=get('lpips_ablation'); b=get('rtts_native'); c=get('teacher_n5')
rows=[]
for key in ('val','test','nh21'):
    for w,rec in a.items():
        run=rec[key]
        rows.append([names[key],w,*[v(run['mean'],k,run['sample_sd']) for k in ('psnr','ssim')]])
tabs=[table('lpips-pair','Effect of the LPIPS coefficient with MSE weight 0.5 and no teacher. Each entry gives the mean and sample SD across three seed-level means. The weight-0.1 runs were reused.',['Subset','LPIPS weight','PSNR (dB)','SSIM'],rows)]
tabs.append(table('lpips-rtts','LPIPS coefficient and appearance on ten RTTS images at 512 pixels square.',['LPIPS weight','FADE','BRISQUE','Saturation'],[[w,*quality(u['rtts']['mean'],u['rtts']['sample_sd'])] for w,u in a.items()]))
arms={'baseline_n1':'Original $N=1$','baseline_n3':'Original $N=3$','pure':'Pure-GT','distill':'Distilled'}
rows=[[s,arms[k],*quality(u['mean'],u['sd'])] for s in ('128','512','native') for k,u in b[s].items()]
tabs.append(table('native','Resolution effects on ten RTTS scenes. The 128-pixel pilot used seed 17 and separate adapted weights. Native and 512-pixel evaluations share weights. SDs describe three adaptation seeds.',['Scale','Model','FADE','BRISQUE','Saturation'],rows))
rows=[]
for k,u in c.items():
    for n in (1,3,5):
        m=u['n'+str(n)]
        fields=[v(m,'psnr'),v(m,'ssim'),'---','---','---'] if k!='rtts' else ['---','---',*quality(m,None)]
        rows.append([names[k],str(n),*fields])
tabs.append(table('teacher5','Official EMA sampler on the paired subsets at 256 pixels square and on RTTS at 512 pixels square. One- and three-step scores are archived results.',['Subset','$N$','PSNR','SSIM','FADE','BRISQUE','Sat.'],rows))
args.output.write_text('\n\\clearpage\n'.join(tabs),encoding='utf8')