from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt,json,torch
OUT=Path('reproduced_results/extension'); base=Path('results')
REFERENCE_RESULTS=base
def reference_file(filename):
    filename = Path(filename)
    folder = '01_csv' if filename.suffix == '.csv' else ('02_images' if filename.suffix == '.png' else '03_other')
    return REFERENCE_RESULTS / folder / filename

manifest=pd.read_csv(OUT/'holdout_manifest.csv',dtype={'image_id':str});ids=set(manifest.image_id);assert len(ids)==40
frames=[]
for file,count in [('holdout_baselines.csv',960),('holdout_fixed.csv',240),('holdout_mixed.csv',240)]:
    d=pd.read_csv(OUT/file,dtype={'image_id':str});assert len(d)==count and set(d.image_id)==ids;frames.append(d)
d=pd.concat(frames,ignore_index=True);keys=['image_id','scenario','noise_sigma','method'];assert not d.duplicated(keys).any();assert np.isfinite(d[['psnr_db','ssim']]).all().all()
d.to_csv(OUT/'holdout_all.csv',index=False)
metrics=['psnr_db','ssim']; summary=d.groupby(['scenario','noise_sigma','method'])[metrics].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(OUT/'holdout_summary.csv',index=False)
loc=d[d.noise_sigma==.05].groupby(['scenario','method'])[['local_psnr','local_ssim','flat_mae','edge_mae','gradient_mae']].mean().reset_index();loc.to_csv(OUT/'local_summary.csv',index=False)
w=pd.read_csv(OUT/'wiener_mismatch.csv',dtype={'image_id':str});assert len(w)==400 and set(w.image_id)==ids;ws=w.groupby(['scenario','assumed'])[metrics].agg(['mean','std']);ws.columns=['_'.join(c) for c in ws.columns];ws.reset_index().to_csv(OUT/'wiener_summary.csv',index=False)
# Paired differences: 40 original photographs are the units, not 240 conditions.
rng=np.random.default_rng(2026);index=rng.integers(0,40,size=(10000,40)); rows=[]
def interval(a,b,meta):
    diff=a.sort_index()-b.sort_index();assert len(diff)==40 and not diff.isna().any();x=diff.to_numpy();ci=np.quantile(x[index].mean(1),[.025,.975]);rows.append(dict(**meta,mean=x.mean(),lo=ci[0],hi=ci[1],n=40))
for (sc,noise),part in d.groupby(['scenario','noise_sigma']):
    for metric in metrics:
        p=part.pivot(index='image_id',columns='method',values=metric)
        for a,b in [('CNN fixed','CNN исходная'),('CNN mixed','CNN fixed'),('CNN mixed','Винер'),('CNN mixed','Гаусс')]:interval(p[a],p[b],dict(experiment='CNN',scenario=sc,noise_sigma=noise,metric=metric,contrast=a+' − '+b))
for sc,part in w.groupby('scenario'):
    actual=2 if sc.startswith('A') else 9
    for metric in metrics:
        p=part.pivot(index='image_id',columns='assumed',values=metric)
        for assumed in p.columns:
            if assumed!=actual:interval(p[assumed],p[actual],dict(experiment='Wiener',scenario=sc,noise_sigma=.05,metric=metric,contrast=f'{assumed:g} − {actual:g}'))
ci=pd.DataFrame(rows);ci.to_csv(OUT/'paired_extension.csv',index=False)
# Full and crop ranks for all methods, count different winners (no human preference claim).
rows=[]
for (sc,id),part in d[(d.noise_sigma==.05)&(d.method!='Вход')].groupby(['scenario','image_id']):
    for metric in metrics:
        a=part.loc[part[metric].idxmax(),'method'];b=part.loc[part[{'psnr_db':'local_psnr','ssim':'local_ssim'}[metric]].idxmax(),'method'];rows.append(dict(scenario=sc,image_id=id,metric=metric,global_best=a,local_best=b,disagree=a!=b))
ranks=pd.DataFrame(rows);ranks.to_csv(OUT/'global_local_ranks.csv',index=False)
# Plots generated directly from recorded data.
fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
for ax,(sc,part) in zip(axes,ws.reset_index().groupby('scenario')):
    ax.plot(part.assumed,part.psnr_db_mean,'o-',label='Винер');ax.axvline(2 if sc.startswith('A') else 9,ls='--',color='gray',label='Истинное ядро')
    gauss=d.query("scenario==@sc and noise_sigma==.05 and method=='Гаусс'").psnr_db.mean();ax.axhline(gauss,ls=':',label='Гаусс');ax.set(xlabel='Предполагаемая σ, пикс.' if sc.startswith('A') else 'Предполагаемая длина, пикс.',ylabel='PSNR, дБ',title='A: гауссово размытие' if sc.startswith('A') else 'B: смаз');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(OUT/'wiener_mismatch.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
for name,label in [('fixed','Фиксированный шум'),('mixed','Смешанный шум')]:
    h=pd.read_csv(OUT/f'{name}_history.csv');axes[0].plot(h.epoch,h.val_mean,label=label);axes[1].plot(h.epoch,h.val_high,label=label)
for ax,title in zip(axes,['Средняя ошибка по трём уровням','Ошибка при сильном шуме 0,10']):ax.axvline(20,color='gray',ls='--',lw=1);ax.set(xlabel='Эпоха',ylabel='MSE',title=title);ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(OUT/'training_comparison.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
for i,(sc,part) in enumerate(d.groupby('scenario')):
    for j,metric in enumerate(metrics):
        ax=axes[i,j];group=part.groupby(['noise_sigma','method'])[metric].mean().unstack();
        for name in ['Гаусс','Винер','CNN исходная','CNN fixed','CNN mixed']:ax.plot(group.index,group[name],marker='o',label=name)
        ax.set(xlabel='σ шума',ylabel='PSNR, дБ' if j==0 else 'SSIM',title=('A' if i==0 else 'B')+': '+('PSNR' if j==0 else 'SSIM'));ax.grid(alpha=.2)
        if i==0 and j==0:ax.legend(fontsize=7)
fig.savefig(OUT/'cnn_robustness.png',dpi=180);plt.close(fig)
# Exact original training check, on same software environment.
h=pd.read_csv(OUT/'fixed_history.csv');o=pd.read_csv(reference_file('training_history.csv'));a=torch.load(OUT/'fixed_epoch20.pt',weights_only=True);b=torch.load(reference_file('cnn_weights.pt'),weights_only=True)
checks={'train_mse_max_diff':float((h.train_mse.iloc[:20]-o.train_mse).abs().max()),'val_mse_max_diff':float((h.val_mid.iloc[:20]-o.val_mse).abs().max()),'weight_max_diff':max(float((a[k]-b[k]).abs().max()) for k in a),'holdout_n':len(ids),'holdout_rows':len(d),'mismatch_rows':len(w),'visual_rows':len(pd.read_csv(OUT/'visual_local.csv'))}
if (OUT/'validation_grid_recomputed.csv').exists():
    a=pd.read_csv(OUT/'validation_grid_recomputed.csv');b=pd.read_csv(reference_file('validation_grid.csv'));k=['image_id','scenario','method','parameter'];a=a.sort_values(k).reset_index(drop=True);b=b.sort_values(k).reset_index(drop=True);checks['validation_grid_max_diff']=(a[metrics]-b[metrics]).abs().max().to_dict()
(OUT/'verification.json').write_text(json.dumps(checks,indent=2));print(checks);print(summary.round(4));print(ranks.groupby(['scenario','metric']).disagree.sum())
