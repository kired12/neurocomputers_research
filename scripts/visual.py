from original_functions import *
from evaluate import infer,local
OUT=Path('reproduced_results/extension');OUT.mkdir(parents=True, exist_ok=True)
original_test=pd.read_csv(reference_file('test_metrics.csv'),dtype={'image_id':str})
mid=original_test[original_test.noise_sigma==.05]
wide=mid.pivot(index=['image_id','scenario'],columns='method',values='psnr_db')
# Сохраняем исходные правила отбора. Если кандидатов нет, пропускаем только этот пример.
examples = []
w = mid[mid.method == 'Винер'].copy()
if not w.empty:
    w['distance'] = (w.delta_psnr_db - w.delta_psnr_db.median()).abs()
    typical = w.sort_values(['distance', 'image_id', 'scenario']).iloc[0]
    examples.append(('typical', typical.image_id, typical.scenario, .05))
else:
    print('typical: нет результатов Винера при шуме 0,05')

diff = (wide['CNN'] - wide['Гаусс']).dropna() if {'CNN', 'Гаусс'} <= set(wide.columns) else pd.Series(dtype=float)
if not diff.empty:
    low, high = diff.idxmin(), diff.idxmax()
    examples.extend([('cnn_worse', low[0], low[1], .05), ('cnn_better', high[0], high[1], .05)])
else:
    print('cnn_worse / cnn_better: нет сопоставимых результатов CNN и Гаусса')

negative = original_test[
    (original_test.method == 'Гаусс') & (original_test.delta_psnr_db < 0) & (original_test.delta_ssim < 0)
].sort_values('delta_psnr_db')
if not negative.empty:
    case = negative.iloc[0]
    examples.append(('gauss_harms', case.image_id, case.scenario, case.noise_sigma))
else:
    print('gauss_harms: нет случая одновременного снижения PSNR и SSIM')

examples.extend([('discordant_A', '388018', 'A: Gaussian', .05),
                 ('discordant_B', '250047', 'B: Motion', .05)])
net=RestorationCNN();net.load_state_dict(torch.load(reference_file('cnn_weights.pt'),weights_only=True,map_location='cpu'));net.eval()
rows=[]
for label,id,scenario,sigma in examples:
    matches = manifest[manifest.image_id == id]
    if matches.empty:
        print(f'{label}: изображение {id} отсутствует в манифесте')
        continue
    r=matches.iloc[0];original=read_image(DATA_DIR/r.file);kernel=kernels[scenario];_,damaged,_=degrade(original,kernel,sigma,image_seed(id))
    arrs={'Оригинал':original,'Вход':damaged,'Гаусс':restore_gaussian(damaged,parameters[scenario,'Гаусс']),'Винер':restore_wiener(damaged,kernel,parameters[scenario,'Винер']),'CNN':infer(net,damaged)}
    fig,axes=plt.subplots(2,5,figsize=(11,4.7),layout='constrained');h,w=original.shape[:2];y,x=(h-128)//2,(w-128)//2
    for j,(name,arr) in enumerate(arrs.items()):
        crop=arr[y:y+128,x:x+128];axes[0,j].imshow(crop);axes[0,j].axis('off')
        if name=='Оригинал': axes[0,j].set_title(name)
        else:
            p,s=metrics(original,arr);lc=local(original,arr);rows.append(dict(case=label,image_id=id,scenario=scenario,noise_sigma=sigma,method=name,psnr_db=p,ssim=s,**lc));axes[0,j].set_title(f'{name}\n{p:.2f} / {s:.3f}\n{lc["local_psnr"]:.2f} / {lc["local_ssim"]:.3f}',fontsize=9)
        err=np.mean(np.abs(original-arr),axis=2);im=axes[1,j].imshow(err[y:y+128,x:x+128],cmap='magma',vmin=0,vmax=.25);axes[1,j].axis('off')
    fig.colorbar(im,ax=axes[1,:],shrink=.75,label='MAE RGB');fig.suptitle(f'{id}, {scenario}, шум {sigma:g}\nPSNR / SSIM: полный кадр (верхняя строка чисел), фрагмент (нижняя)')
    if label != 'cnn_better' or (id,scenario,sigma) != ('250047','B: Motion',.05):
        fig.savefig(OUT/f'visual_{label}.png',dpi=180)
    plt.close(fig)
columns = ['case', 'image_id', 'scenario', 'noise_sigma', 'method', 'psnr_db', 'ssim',
           'local_psnr', 'local_ssim', 'flat_mae', 'edge_mae', 'gradient_mae']
pd.DataFrame(rows, columns=columns).to_csv(OUT/'visual_local.csv',index=False)
print('visual done',len(rows))
