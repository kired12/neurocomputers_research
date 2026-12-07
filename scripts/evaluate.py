import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Вычисляет метрики дополнительного теста.')
    parser.add_argument('mode', choices=('classic', 'fixed', 'mixed'))
    args = parser.parse_args()

from original_functions import *

OUT=Path('reproduced_results/extension')
# Independent subset not in the original 80-image evaluation.
holdout=manifest.query("split=='test' and not selected").iloc[:40].copy()
assert len(holdout)==40
# manifest written in main
def infer(net,x):
    with torch.inference_mode(): return net(torch.from_numpy(x).permute(2,0,1).unsqueeze(0)).clamp(0,1)[0].permute(1,2,0).numpy()
def record(rows,r,scenario,sigma,method,original,result,**extra):
    p,s=metrics(original,result); rows.append(dict(image_id=r.image_id,scenario=scenario,noise_sigma=sigma,method=method,psnr_db=p,ssim=s,**extra))
def local(original,result):
    gray=original.mean(2); gy,gx=np.gradient(gray); mag=np.hypot(gx,gy)
    q20,q80=np.quantile(mag,[.2,.8]); err=np.abs(original-result).mean(2)
    ry,rx=np.gradient(result.mean(2)); h,w=gray.shape; y,x=(h-128)//2,(w-128)//2
    p,s=metrics(original[y:y+128,x:x+128],result[y:y+128,x:x+128])
    return dict(local_psnr=p,local_ssim=s,flat_mae=float(err[mag<=q20].mean()),edge_mae=float(err[mag>=q80].mean()),gradient_mae=float(np.hypot(ry-gy,rx-gx).mean()))
def classic():
    rows=[]; base_rows=[]; net=RestorationCNN(); net.load_state_dict(torch.load(reference_file('cnn_weights.pt'),weights_only=True,map_location='cpu'));net.eval()
    for i,r in enumerate(holdout.itertuples(),1):
        original=read_image(DATA_DIR/r.file)
        for scenario,kernel in kernels.items():
            for sigma in [.025,.05,.1]:
                _,damaged,_=degrade(original,kernel,sigma,image_seed(r.image_id))
                arrs={'Вход':damaged,'Гаусс':restore_gaussian(damaged,parameters[scenario,'Гаусс']),'Винер':restore_wiener(damaged,kernel,parameters[scenario,'Винер']),'CNN исходная':infer(net,damaged)}
                for name,arr in arrs.items():
                    record(base_rows,r,scenario,sigma,name,original,arr,**(local(original,arr) if sigma==.05 else {}))
                if sigma==.05:
                    grid=[1,1.5,2,2.5,3] if scenario.startswith('A') else [5,7,9,11,13]
                    for v in grid:
                        assumed=gaussian_kernel(GAUSSIAN_SIZE,v) if scenario.startswith('A') else motion_kernel(v)
                        arr=arrs['Винер'] if v in [2,9] else restore_wiener(damaged,assumed,parameters[scenario,'Винер'])
                        record(rows,r,scenario,sigma,'Винер',original,arr,assumed=v)
        if i%10==0:
            print('classic',i,flush=True);pd.DataFrame(rows).to_csv(OUT/'wiener_mismatch.csv',index=False);pd.DataFrame(base_rows).to_csv(OUT/'holdout_baselines.csv',index=False)
    assert len(rows)==len(holdout)*2*5 and len(base_rows)==len(holdout)*2*3*4

def networks(which):
    models={}
    for name,file in ([('CNN fixed','fixed.pt')] if which=='fixed' else [('CNN mixed','mixed.pt')]):
        net=RestorationCNN();net.load_state_dict(torch.load(OUT/file,weights_only=True,map_location='cpu'));net.eval();models[name]=net
    rows=[]
    for i,r in enumerate(holdout.itertuples(),1):
        original=read_image(DATA_DIR/r.file)
        for scenario,kernel in kernels.items():
            for sigma in [.025,.05,.1]:
                _,damaged,_=degrade(original,kernel,sigma,image_seed(r.image_id))
                for name,net in models.items():
                    arr=infer(net,damaged);record(rows,r,scenario,sigma,name,original,arr,**(local(original,arr) if sigma==.05 else {}))
        if i%10==0:print('networks',i,flush=True);pd.DataFrame(rows).to_csv(OUT/f'holdout_{which}.csv',index=False)
    assert len(rows)==len(holdout)*2*3
if __name__=='__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(OUT/'holdout_manifest.csv',index=False)
    torch.set_num_threads(2)
    if args.mode == 'classic':
        classic()
    else:
        networks(args.mode)
