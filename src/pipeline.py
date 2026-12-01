"""Pipeline reproducible. Ejecutar desde la raíz: python -m src.pipeline."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from statsmodels.tsa.stattools import adfuller
import joblib
from .data import ROOT, download, features
from .splits import SIZES, STRATEGIES, windows, split_indices
from .metrics import metrics, bds_h1


def paths(root):
    root = Path(root)
    for p in ('data', 'results', 'notebooks/figs', 'app', 'results/predictions'):
        (root/p).mkdir(parents=True, exist_ok=True)
    return root/'results', root/'notebooks/figs'


def savefig(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def load(root, smoke=False):
    root = Path(root); paths(root)
    p = root/'data/dataset.csv'
    if smoke:
        rng = np.random.default_rng(42)
        n = 420
        x = 20000*np.exp(np.cumsum(.0008 + rng.normal(0,.018,n)))
        pd.DataFrame({'Date': pd.date_range('2020-01-01', periods=n), 'Close': x}).to_csv(p, index=False)
    elif not p.exists():
        download(p)
    elif not p.with_suffix('.source.json').exists():
        raise ValueError('Falta dataset.source.json: descargue el histórico oficial con python -m src.data')
    return features(pd.read_csv(p))


def eda(root, smoke=False):
    r, f = paths(root); df = load(root, smoke)
    df.to_csv(r/'features.csv', index=False)
    # EDA de desarrollo para no inspeccionar el hold-out antes de decidir.
    cutoff = len(df)-max(int(len(df)*.10),56)
    d = df.iloc[:cutoff]; ret = d.LogReturn.dropna()
    d[['Close','LogReturn','Volatility']].describe().to_csv(r/'descriptive.csv')
    rows = []
    for col in ('Close','LogReturn'):
        a = adfuller(d[col].dropna()); rows.append({'variable': col,'ADF':a[0],'pvalue':a[1]})
    pd.DataFrame(rows).to_csv(r/'stationarity.csv',index=False)
    lm,p,_,_ = het_arch(ret, nlags=10)
    pd.DataFrame([{'ARCH_LM':lm,'pvalue':p}]).to_csv(r/'heteroskedasticity.csv',index=False)
    fig, ax = plt.subplots(3,2,figsize=(12,9))
    for a,col in zip(ax.flat[:3],('Close','LogReturn','Volatility')):
        a.plot(d.Date,d[col]); a.set_title(col)
    ax[1,1].hist(ret,bins=45); ax[1,1].set_title('Retornos: histograma')
    plot_acf(ret,lags=30,ax=ax[2,0]); ax[2,0].set_title('ACF retornos')
    plot_acf(ret**2,lags=30,ax=ax[2,1]); ax[2,1].set_title('ACF retornos²')
    savefig(fig,f/'eda.png')
    return df


def target_data(df, target):
    # Corte temporal idéntico para ambos objetivos; volatilidad pierde solo el warm-up.
    cutdate = df.Date.iloc[len(df)-max(int(len(df)*.10),56)]
    sub = df[['Date',target]].dropna().reset_index(drop=True)
    n = int((sub.Date < cutdate).sum())
    return sub[target].to_numpy(), sub.Date.to_numpy(), n


def grid(smoke):
    if smoke:
        return [((32,),(False,)),((64,),(False,)),((32,),(True,)),((64,32),(False,False)),((32,32,32),(False,True,False))]
    return [(a,m) for k in range(1,4) for a in itertools.product((32,64,128,256),repeat=k) for m in itertools.product((False,True),repeat=k)]


def search(root, df, target, smoke=False, exhaustive=False):
    from .model import fit, predict
    r,f=paths(root); values,dates,n=target_data(df,target)
    prefix='' if target=='Close' else 'volatility_'
    epochs=2 if smoke else 30
    pairs=list(itertools.product(SIZES,SIZES)) if exhaustive else [(14,14)]
    winners={}
    for L,H in pairs:
        x,y,_=windows(values[:n],L,H)
        train,val=split_indices(n,L,H,'forwardChaining',smoke)[-1]
        records=[]; curves={}
        for i,(arch,mask) in enumerate(grid(smoke)):
            model,sx,sy,hist=fit(x[train-L],y[train-L],x[val-L],y[val-L],arch,mask,epochs)
            best=int(np.argmin(hist['val_rmse']))
            # Train/val en modo inferencia, misma época restaurada y escala original.
            tr=float(np.sqrt(np.mean((y[train-L]-predict(model,sx,sy,x[train-L]))**2)))
            va=float(np.sqrt(np.mean((y[val-L]-predict(model,sx,sy,x[val-L]))**2)))
            gap=abs(tr-va)/max(va,1e-12)
            records.append({'id':i,'arquitectura':json.dumps(arch),'dropout_mask':json.dumps(mask),'layers':len(arch),'width':sum(arch)/len(arch),'dropout_count':sum(mask),'best_val_rmse':va,'train_rmse':tr,'last_train_rmse_scaled':hist['rmse'][-1],'gap':abs(tr-va),'gap_ratio':gap,'best_epoch':best+1,'holdout_rmse':np.nan})
            curves[i]=hist
        tab=pd.DataFrame(records); tab['balanced']=tab.gap_ratio<.15
        tab=tab.sort_values(['balanced','best_val_rmse'],ascending=[False,True])
        tab.to_csv(r/f'{prefix}architecture_search_lag{L}_h{H}.csv',index=False)
        tab.head(5).to_csv(r/f'{prefix}top5_lag{L}_h{H}.csv',index=False)
        (r/f'{prefix}architecture_curves_lag{L}_h{H}.json').write_text(json.dumps(curves))
        fig,axes=plt.subplots(1,3,figsize=(12,3.8))
        for ax,(_,row) in zip(axes,tab.head(3).iterrows()):
            hist=curves[int(row.id)]; ax.plot(hist['rmse'],label='train'); ax.plot(hist['val_rmse'],label='val'); ax.set_title(f"#{int(row.id)}: {row.arquitectura}"); ax.set_xlabel('Época'); ax.set_ylabel('RMSE escalado'); ax.legend()
        savefig(fig,f/f'{prefix}top3_lag{L}_h{H}.png')
        for col in ('layers','width','dropout_count'):
            tab.groupby(col)[['best_val_rmse','gap_ratio']].agg(['mean','median','min']).to_csv(r/f'{prefix}architecture_effect_{L}_{H}_{col}.csv')
        winners[(L,H)]=tab.iloc[0].to_dict()
    table=[]
    for L,H in itertools.product(SIZES,SIZES):
        key=(L,H) if exhaustive else (14,14)
        row=winners[key]; table.append({'lag':L,'H':H,'source_lag':key[0],'source_H':key[1],**row})
        if not exhaustive and (L,H)!=key:
            # No fingir una búsqueda individual: archivo de referencia explícito.
            pd.DataFrame([{'lag':L,'H':H,'source_lag':14,'source_H':14,'status':'reused_not_searched','arquitectura':row['arquitectura'],'dropout_mask':row['dropout_mask']}]).to_csv(r/f'{prefix}architecture_search_lag{L}_h{H}.csv',index=False)
    pd.DataFrame(table).to_csv(r/f'{prefix}best_architectures.csv',index=False)


def prediction_file(r,prefix,L,H,strategy,fold,split,origins,dates,y,yp,naive):
    h=np.tile(np.arange(1,H+1),len(origins)); o=np.repeat(origins,H)
    path=r/'predictions'/f'{prefix}L{L}_H{H}_{strategy}_{fold}_{split}.csv.gz'
    pd.DataFrame({'origin_date':dates[o-1],'target_date':dates[o+h-1],'step':h,'actual':y.ravel(),'predicted':yp.ravel(),'naive':naive.ravel(),'residual':(y-yp).ravel()}).to_csv(path,index=False,compression='gzip')
    return path


def evaluate_rows(rows, base, y, yp, origins, bds=True):
    m=metrics(y,yp); p,n=bds_h1(origins,y[:,0]-yp[:,0]) if bds else (np.nan,0)
    rows.append({**base,'step':0,**{k:float(np.mean(v)) for k,v in m.items()},'BDS_pvalue_h1':p,'BDS_n':n,'n_samples':len(y)})
    for h in range(y.shape[1]):
        rows.append({**base,'step':h+1,**{k:float(v[h]) for k,v in m.items()},'BDS_pvalue_h1':p if h==0 else np.nan,'BDS_n':n if h==0 else 0,'n_samples':len(y)})


def train(root,df,target,smoke=False):
    from .model import fit,predict,refit
    r,f=paths(root); values,dates,n=target_data(df,target)
    prefix='' if target=='Close' else 'volatility_'
    config=pd.read_csv(r/f'{prefix}best_architectures.csv'); rows=[]; epochs=2 if smoke else 30; splits=[]; epoch_by={}
    for row in config.itertuples():
        L,H=int(row.lag),int(row.H); a=json.loads(row.arquitectura); m=json.loads(row.dropout_mask)
        x,y,_=windows(values[:n],L,H)
        for strategy in STRATEGIES:
            for fold,(tr,va) in enumerate(split_indices(n,L,H,strategy,smoke),1):
                xt,yt,xv,yv=x[tr-L],y[tr-L],x[va-L],y[va-L]
                model,sx,sy,hist=fit(xt,yt,xv,yv,a,m,epochs,42+fold)
                epoch_by.setdefault((L,H,strategy),[]).append(int(np.argmin(hist['val_rmse']))+1)
                for split,orig,xx,yy in [('train',tr,xt,yt),('val',va,xv,yv)]:
                    yp=predict(model,sx,sy,xx); naive=np.repeat(xx[:,-1:],H,axis=1)
                    prediction_file(r,prefix,L,H,strategy,fold,split,orig,dates,yy,yp,naive)
                    for name,pp in [('MLP',yp),('Naive',naive)]:
                        evaluate_rows(rows,dict(lag=L,H=H,strategy=strategy,fold=fold,split=split,model=name),yy,pp,orig,bds=(split=='val' and name=='MLP'))
                    splits.extend({'lag':L,'H':H,'strategy':strategy,'fold':fold,'split':split,'target_start':str(dates[o])[:10]} for o in orig)
        print(f'{target}: L={L}, H={H} terminado',flush=True)
    tab=pd.DataFrame(rows); tab.to_csv(r/f'{prefix}metrics_by_step_fold.csv',index=False)
    pd.DataFrame(splits).to_csv(r/f'{prefix}split_origins.csv.gz',index=False,compression='gzip')
    val=tab[(tab.split=='val')&(tab.step==0)]
    keys=['lag','H','strategy','model']; cols=['RMSE','MAPE','MAE','MSE','BDS_pvalue_h1']
    summary=val.groupby(keys)[cols].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]; summary=summary.reset_index(); summary.to_csv(r/f'{prefix}validation_summary.csv',index=False)
    mlp=summary[summary.model=='MLP']; mlp.pivot(index='lag',columns=['strategy','H'],values='RMSE_mean').to_csv(r/f'{prefix}lag_horizon_rmse.csv')
    # Selección operativa causal: comparar las tres, pero no desplegar una no causal.
    selected=mlp[mlp.strategy=='forwardChaining'].sort_values(['H','RMSE_mean']).groupby('H',as_index=False).first()
    selected.to_csv(r/f'{prefix}selected_models.csv',index=False)
    holdrows=[]; metadata={}
    for choice in selected.itertuples():
        L,H=int(choice.lag),int(choice.H); spec=config[(config.lag==L)&(config.H==H)].iloc[0]
        a=json.loads(spec.arquitectura); m=json.loads(spec.dropout_mask)
        x,y,orig=windows(values,L,H); trainmask=orig+H<=n; holdmask=orig>=n
        ep=int(np.median(epoch_by[(L,H,'forwardChaining')]))
        model,sx,sy=refit(x[trainmask],y[trainmask],a,m,ep)
        xx,yy,oo=x[holdmask],y[holdmask],orig[holdmask]; yp=predict(model,sx,sy,xx); naive=np.repeat(xx[:,-1:],H,axis=1)
        prediction_file(r,prefix,L,H,'final',0,'holdout',oo,dates,yy,yp,naive)
        for name,pp in [('MLP',yp),('Naive',naive)]:
            evaluate_rows(holdrows,dict(lag=L,H=H,strategy='forwardChaining',fold=0,split='holdout',model=name),yy,pp,oo,bds=name=='MLP')
        model.save(Path(root)/'app'/f'{prefix}model_h{H}.keras'); joblib.dump({'x':sx,'y':sy},Path(root)/'app'/f'{prefix}scalers_h{H}.joblib')
        metadata[str(H)]={'lag':L,'architecture':a,'dropout_mask':m,'epochs':ep,'target':target,'holdout_start':str(dates[n])[:10],'source':'synthetic_smoke' if smoke else 'Binance BTCUSDT','last_lags':values[-L:].tolist()}
    pd.DataFrame(holdrows).to_csv(r/f'{prefix}holdout_metrics.csv',index=False)
    (Path(root)/'app'/f'{prefix}metadata.json').write_text(json.dumps(metadata,indent=2))
    return tab


def diagnostics(root,target):
    r,f=paths(root); prefix='' if target=='Close' else 'volatility_'
    df=pd.read_csv(r/f'{prefix}metrics_by_step_fold.csv'); hold=pd.read_csv(r/f'{prefix}holdout_metrics.csv')
    val=df[(df.split=='val')&(df.model=='MLP')]; agg=val[val.step==0]
    fig,axes=plt.subplots(1,3,figsize=(15,4),sharey=True)
    for ax,strategy in zip(axes,STRATEGIES):
        sub=agg[agg.strategy==strategy]
        for L in SIZES:
            v=sub[sub.lag==L].groupby('H').RMSE.mean(); ax.plot(v.index,v.values,marker='o',label=f'L={L}')
        ax.set_title(strategy); ax.set_xlabel('Horizonte H'); ax.set_ylabel('RMSE validación'); ax.legend()
    savefig(fig,f/f'{prefix}rmse_vs_horizon.png')
    selected=pd.read_csv(r/f'{prefix}selected_models.csv')
    fig,axes=plt.subplots(4,2,figsize=(12,12)); residual_rows=[]
    for i,row in enumerate(selected.itertuples()):
        L,H=int(row.lag),int(row.H)
        p=pd.read_csv(r/'predictions'/f'{prefix}L{L}_H{H}_final_0_holdout.csv.gz'); p=p[p.step==1]
        axes[i,0].plot(pd.to_datetime(p.target_date),p.residual); axes[i,0].axhline(0,color='black'); axes[i,0].set_title(f'Hold-out H={H}: residuos h=1')
        plot_acf(p.residual,lags=min(20,len(p)//2-1),ax=axes[i,1]); axes[i,1].set_title(f'ACF H={H}')
        lb=acorr_ljungbox(p.residual,lags=[min(10,len(p)//3)],return_df=True)
        residual_rows.append({'lag':L,'H':H,'mean_error':p.residual.mean(),'std_error':p.residual.std(),'Ljung_Box_p':lb.lb_pvalue.iloc[0]})
    savefig(fig,f/f'{prefix}holdout_residuals.png'); pd.DataFrame(residual_rows).to_csv(r/f'{prefix}holdout_residual_diagnostics.csv',index=False)
    for L,H in itertools.product(SIZES,SIZES):
        sub=val[(val.lag==L)&(val.H==H)]; fig,axes=plt.subplots(2,1,figsize=(8,7))
        for strategy,g in sub.groupby('strategy'):
            a=g[g.step==0]; axes[0].plot(a.fold,a.RMSE,marker='o',label=strategy)
            b=g[g.step>0].groupby('step').RMSE.mean(); axes[1].plot(b.index,b.values,label=strategy)
        for ax in axes: ax.legend(); ax.set_ylabel('RMSE validación')
        axes[0].set_xlabel('Fold'); axes[1].set_xlabel('Paso h'); savefig(fig,f/f'{prefix}rmse_L{L}_H{H}.png')
        deployed_L=int(selected[selected.H==H].iloc[0].lag)
        ho=pd.read_csv(r/'predictions'/f'{prefix}L{deployed_L}_H{H}_final_0_holdout.csv.gz'); ho=ho[ho.step==1]
        fig,axes=plt.subplots(3,3,figsize=(16,9))
        for col,strategy in enumerate(STRATEGIES):
            order=sub[(sub.strategy==strategy)&(sub.step==0)].sort_values('RMSE'); picks=[order.iloc[0],order.iloc[len(order)//2],order.iloc[-1]]
            for j,(rank,foldrow) in enumerate(zip(('Mejor','Mediano','Peor'),picks)):
                ax=axes[j,col]; fold=int(foldrow.fold)
                for split in ('train','val'):
                    d=pd.read_csv(r/'predictions'/f'{prefix}L{L}_H{H}_{strategy}_{fold}_{split}.csv.gz'); d=d[d.step==1]
                    for field in ('actual','predicted'):
                        t=pd.to_datetime(d.target_date); chunks=np.split(np.arange(len(d)),np.where(t.diff().dt.days.fillna(1).to_numpy()!=1)[0]);
                        for k,ix in enumerate(chunks):
                            ax.plot(t.iloc[ix],d[field].iloc[ix],lw=.7,label=f'{split} {field}' if k==0 else None,color={'trainactual':'C0','trainpredicted':'C1','valactual':'C2','valpredicted':'C3'}[split+field])
                ax.plot(pd.to_datetime(ho.target_date),ho.actual,lw=.8,label='hold-out actual',color='C4')
                if L==deployed_L: ax.plot(pd.to_datetime(ho.target_date),ho.predicted,lw=.8,label='hold-out pred. final',color='C5')
                ax.set_title(f'{strategy} | {rank} #{fold}'); ax.tick_params(axis='x',labelrotation=25)
                if j==0: ax.legend(fontsize=6)
        savefig(fig,f/f'{prefix}predictions_L{L}_H{H}.png')
    split=pd.read_csv(r/f'{prefix}split_origins.csv.gz'); split=split[(split.lag==14)&(split.H==14)]
    all_dates=pd.to_datetime(pd.read_csv(r/'features.csv').Date); hstart=all_dates.iloc[-max(int(len(all_dates)*.1),56)]
    fig,axes=plt.subplots(3,1,figsize=(12,7))
    for ax,strategy in zip(axes,STRATEGIES):
        sub=split[split.strategy==strategy]
        for kind,color in [('train','C0'),('val','C1')]:
            d=sub[sub.split==kind]; ax.scatter(pd.to_datetime(d.target_start),d.fold,s=4,c=color,label=kind,marker='s')
        ax.axvspan(hstart,all_dates.iloc[-1],alpha=.2,color='C2',label='hold-out'); ax.set_title(strategy); ax.set_ylabel('Fold'); ax.legend(loc='upper left',fontsize=7)
    savefig(fig,f/f'{prefix}splits.png')
    text=[f'# Resultados: {target}', '', 'Datos sintéticos: solo prueba técnica.' if json.loads((Path(root)/'app'/f'{prefix}metadata.json').read_text())['7']['source']=='synthetic_smoke' else 'Datos de Binance BTCUSDT.', '', '## Comparación de estrategias (RMSE medio de las 16 configuraciones)']
    for strategy,group in agg.groupby('strategy'): text.append(f'- {strategy}: {group.groupby(["lag","H"]).RMSE.mean().mean():.4f}.')
    text.extend(['','Forward Chaining se usa para selección operativa porque entrena solo con el pasado; las demás estrategias son comparadores no causales. Los p-valores BDS no son prueba de independencia cuando superan 0.05; la media es descriptiva.','', '## Evaluación final por horizonte'])
    for row in selected.itertuples():
        H=int(row.H); m=hold[(hold.H==H)&(hold.step==0)].set_index('model'); a=m.loc['MLP']; b=m.loc['Naive']; text.append(f'- H={H}, L={row.lag}: RMSE validación {row.RMSE_mean:.4f}; hold-out MLP {a.RMSE:.4f}, persistencia {b.RMSE:.4f}; BDS p={a.BDS_pvalue_h1:.4g}. El MLP {"supera" if a.RMSE<b.RMSE else "no supera"} persistencia por RMSE.')
    text.extend(['','## Arquitecturas','La búsqueda representativa reutiliza una topología en todos los pares; no permite concluir que es óptima individualmente. Use --exhaustive para contrastar cambios. Las tablas architecture_effect resumen asociaciones descriptivas de profundidad, ancho y dropout; no son efectos causales.','', '## Degradación por horizonte (Forward Chaining)'])
    for L in SIZES:
        a=agg[(agg.strategy=='forwardChaining')&(agg.lag==L)].groupby('H').RMSE.mean(); text.append(f'- L={L}: '+', '.join(f'H={h}: {v:.4f}' for h,v in a.items())+'.')
    (r/f'{prefix}analysis.md').write_text('\n'.join(text),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--stage',choices=['all','eda','search','train','diagnostics'],default='all'); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--smoke',action='store_true'); p.add_argument('--exhaustive',action='store_true'); p.add_argument('--target',choices=['Close','Volatility','both'],default='both'); args=p.parse_args()
    root=args.root.resolve()
    if args.smoke and root==ROOT: root=ROOT/'demo'
    if not args.smoke and root==ROOT/'demo': p.error('demo se reserva para smoke')
    df=eda(root,args.smoke) if args.stage in ('eda','all') else (load(root,args.smoke) if args.stage!='diagnostics' else None)
    if args.stage=='eda': return
    for target in (('Close','Volatility') if args.target=='both' else (args.target,)):
        if args.stage in ('all','search'): search(root,df,target,args.smoke,args.exhaustive)
        if args.stage in ('all','train'): train(root,df,target,args.smoke)
        if args.stage in ('all','diagnostics'): diagnostics(root,target)

if __name__=='__main__': main()
