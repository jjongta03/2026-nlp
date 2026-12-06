"""Train a small RGB road-profile model; logs/checkpoints survive interruption."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training'))
import numpy as np
import torch
from torch import nn
from road_model import RoadNet,Y

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT/'output/road_geometry_data/road_data.npz')
    parser.add_argument('--output',type=Path,default=ROOT/'output/road_geometry_training')
    parser.add_argument('--epochs',type=int,default=80)
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--device',default='xpu:0')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.manual_seed(20261130);np.random.seed(20261130)
    data=np.load(args.data)
    images=torch.from_numpy(data['images'].transpose(0,3,1,2).copy())
    truth=torch.from_numpy(data['x']);visible=torch.from_numpy(data['valid'])
    widths=torch.from_numpy(data['half_width']);split=data['split']
    ids={s:np.flatnonzero(split==v) for s,v in [('train',0),('val',1),('test',2)]}
    device=torch.device(args.device)
    model=RoadNet().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0002,foreach=False)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.00002)
    history=[];first=0;best=float('inf')
    if args.resume:
        saved=torch.load(args.output/'last.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);first=saved['epoch']+1;best=saved['best'];history=saved['history']
    weights=torch.tensor(np.clip(12/(np.asarray(Y)+9),.12,1),device=device,dtype=torch.float32)
    started=time.perf_counter()

    def evaluate(indices):
        model.eval();pred=[]
        with torch.no_grad():
            for start in range(0,len(indices),args.batch):
                batch=indices[start:start+args.batch]
                pred.append(model(images[batch].to(device,dtype=torch.float32)/255).cpu().numpy())
        output=np.concatenate(pred);target=truth[indices].numpy();mask=visible[indices].numpy()
        error=np.abs(output[:,:len(Y)]-target);near=(np.asarray(Y)<=12)[None,:]
        selected=(mask>0)&near;dist=error[selected]
        predicted_valid=output[:,len(Y)*2:len(Y)*3]>.5
        metrics=dict(near_mae_m=float(dist.mean()),near_p90_m=float(np.percentile(dist,90)),
            near_p95_m=float(np.percentile(dist,95)),width_mae_m=float(np.mean(np.abs(output[:,-1]-widths[indices].numpy()))),
            visibility_accuracy=float(np.mean(predicted_valid==(mask>0))),
            accepted_near_fraction=float(np.mean(predicted_valid[near.repeat(len(indices),axis=0)])))
        return metrics,output

    info=dict(torch=torch.__version__,device=str(device),device_name=torch.xpu.get_device_name(0) if device.type=='xpu' else 'CPU',
        parameters=sum(p.numel() for p in model.parameters()),data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        configuration=dict(epochs=args.epochs,batch=args.batch,seed=20261130,optimizer='AdamW',lr=.002,amp=False),
        runtime_inputs='RGB only; no simulator or world state.',split_rule='Map-seed-disjoint train/validation/test',
        training_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),model_script_sha256=hashlib.sha256((ROOT/'training/road_model.py').read_bytes()).hexdigest())
    (args.output/'provenance.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('TRAIN_START',json.dumps(info),flush=True)
    for epoch in range(first,args.epochs):
        model.train();order=ids['train'][np.random.permutation(len(ids['train']))];losses=[]
        for start in range(0,len(order),args.batch):
            batch=order[start:start+args.batch]
            x=images[batch].to(device,dtype=torch.float32)/255
            target=truth[batch].to(device).clone();mask=visible[batch].to(device)
            width=widths[batch].to(device)
            flip=torch.rand((len(batch),1),device=device)>.5
            x=torch.where(flip[:,:,None,None],x.flip(-1),x)
            target=torch.where(flip,-target,target)
            gain=.75+.5*torch.rand((len(batch),3,1,1),device=device)
            offset=(torch.rand((len(batch),1,1,1),device=device)-.5)*.08
            x=(x*gain+offset).clamp(0,1)
            output=model(x);n=len(Y)
            pred,sigma,vis=output[:,:n],output[:,n:n*2],output[:,n*2:n*3]
            w=mask*weights;den=w.sum().clamp_min(1)
            point=(nn.functional.smooth_l1_loss(pred,target,reduction='none',beta=.5)*w).sum()/den
            uncertainty=(((pred-target).detach().abs()/sigma+sigma.log())*w).sum()/den
            visibility=nn.functional.binary_cross_entropy(vis.clamp(.00001,.99999),mask)
            width_loss=nn.functional.smooth_l1_loss(output[:,-1],width,beta=.25)
            loss=point+.08*uncertainty+.15*visibility+.5*width_loss
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,foreach=False)
            optimizer.step();losses.append(float(loss.detach().cpu()))
        scheduler.step()
        metrics,prediction=evaluate(ids['val'])
        score=metrics['near_mae_m']+.5*metrics['width_mae_m']+.1*(1-metrics['visibility_accuracy'])
        record=dict(epoch=epoch+1,seconds=round(time.perf_counter()-started,1),loss=float(np.mean(losses)),score=score,**metrics)
        history.append(record)
        state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        if score<best:
            best=score;torch.save(dict(model=state,epoch=epoch,metrics=metrics),args.output/'best.pt')
        torch.save(dict(model=state,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,best=best,history=history),args.output/'last.pt')
        (args.output/'progress.json').write_text(json.dumps(dict(latest=record,history=history),indent=2),encoding='utf-8')
        print('EPOCH',json.dumps(record),flush=True)
    saved=torch.load(args.output/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(saved['model'])
    val,val_output=evaluate(ids['val']);test,test_output=evaluate(ids['test'])
    mask=(visible[ids['val']].numpy()>0)&(np.asarray(Y)<=12)[None,:]
    ratios=np.abs(val_output[:,:len(Y)]-truth[ids['val']].numpy())/val_output[:,len(Y):len(Y)*2]
    calibration=max(1.,float(np.percentile(ratios[mask],95)))
    result=dict(**info,selected_epoch=saved['epoch']+1,validation=val,test=test,
        uncertainty_95_multiplier=calibration,wall_seconds=round(time.perf_counter()-started,1))
    (args.output/'training_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    np.savez_compressed(args.output/'held_out_predictions.npz',val=val_output,test=test_output,val_ids=ids['val'],test_ids=ids['test'])
    # Export only a CPU inference graph; PyTorch/XPU are training dependencies.
    model=model.to('cpu').eval();dummy=torch.zeros((1,3,96,160))
    torch.onnx.export(model,dummy,str(args.output/'road_geometry.onnx'),opset_version=17,dynamo=False,
        input_names=['rgb'],output_names=['road_geometry'])
    (args.output/'road_geometry.json').write_text(json.dumps(dict(input=[1,3,96,160],target_y=Y,
        output='x14,sigma14,visibility14,physical_half_width',uncertainty_95_multiplier=calibration,
        validation=val,test=test,selected_epoch=saved['epoch']+1),indent=2),encoding='utf-8')
    print('TRAIN_DONE',json.dumps(result),flush=True)

if __name__=='__main__':main()
