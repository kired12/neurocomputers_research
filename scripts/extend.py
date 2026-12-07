from original_functions import *
import original_functions as base
OUT=Path('reproduced_results/extension'); OUT.mkdir(parents=True, exist_ok=True)
train_images=[(r.image_id,read_image(DATA_DIR/r.file)) for r in train_rows.itertuples()]
def patches_at(images,seed,sigma):
    previous=base.NOISE_SIGMA; base.NOISE_SIGMA=sigma
    try: return make_patches(images,seed)
    finally: base.NOISE_SIGMA=previous
val_sets=[patches_at(val_images,SEED+1000,s) for s in [.025,.05,.1]]
def mixed_patches(images,seed):
    a,b,c=[patches_at(images,seed,s) for s in [.025,.05,.1]]
    x,y=b.tensors; x=x.clone(); order=np.random.default_rng(seed+99999).permutation(len(x))
    for i,ds in enumerate([a,b,c]):
        idx=order[i::3]; x[idx]=ds.tensors[0][idx]
    return TensorDataset(x,y)
def validation_loss(model,ds):
    model.eval(); total=0
    with torch.no_grad():
        for x,y in DataLoader(ds,batch_size=BATCH_SIZE): total+=central_mse(model(x),y).item()*len(x)
    return total/len(ds)
def train(label,mixed):
    torch.manual_seed(SEED); net=RestorationCNN().to(DEVICE)
    with torch.no_grad(): torch.rand(1,3,PATCH_SIZE,PATCH_SIZE,device=DEVICE)
    opt=torch.optim.Adam(net.parameters(),lr=LEARNING_RATE)
    rows=[]; best=float('inf'); best_epoch=0; stop_best=float('inf'); stop_epoch=0
    for epoch in range(1,41):
        ds=mixed_patches(train_images,SEED+epoch) if mixed else patches_at(train_images,SEED+epoch,.05)
        loader=DataLoader(ds,batch_size=BATCH_SIZE,shuffle=True,generator=torch.Generator().manual_seed(SEED+epoch))
        net.train(); loss_sum=0
        for x,y in loader:
            opt.zero_grad(); loss=central_mse(net(x),y); loss.backward();opt.step();loss_sum+=loss.item()*len(x)
        losses=[validation_loss(net,v) for v in val_sets]; score=float(np.mean(losses))
        rows.append(dict(epoch=epoch,train_mse=loss_sum/len(ds),val_low=losses[0],val_mid=losses[1],val_high=losses[2],val_mean=score))
        if score<best:
            best=score;best_epoch=epoch;torch.save(net.state_dict(),OUT/f'{label}.pt')
        if score<stop_best-1e-5:stop_best=score;stop_epoch=epoch
        if epoch==20:torch.save(net.state_dict(),OUT/f'{label}_epoch20.pt')
        pd.DataFrame(rows).to_csv(OUT/f'{label}_history.csv',index=False)
        print(label,epoch,round(score,7),round(losses[1],7),flush=True)
        if epoch>=20 and epoch-stop_epoch>=8:break
    print('BEST',label,best_epoch,best,flush=True)
if __name__=='__main__':
    train('fixed',False); train('mixed',True)
