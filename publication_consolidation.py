# EDC final publication evidence consolidation -- CPU only, no training.
from pathlib import Path, PurePosixPath
import os, io, json, re, hashlib, zipfile, csv, shutil, time
import numpy as np
import pandas as pd
from collections import defaultdict

INPUT=Path(os.environ.get("EDC_EVIDENCE_INPUT","/kaggle/input"))
WORK=Path(os.environ.get("EDC_EVIDENCE_WORK","/kaggle/working"))
OUT=WORK/"EDC_FINAL_PUBLICATION_EVIDENCE"
if OUT.exists() and any(OUT.iterdir()): OUT=WORK/f"EDC_FINAL_PUBLICATION_EVIDENCE_{int(time.time())}"
OUT.mkdir(parents=True,exist_ok=True)
ARMS=["cnn_only","green_dual_ph","ph_shuffled_both","cnn_capacity"]
BACKBONES=["effb3","effv2s","convnext_t"]
SEEDS=[42,43,44]
PAIRS=[("cnn_only","green_dual_ph"),("ph_shuffled_both","green_dual_ph"),("cnn_capacity","green_dual_ph"),("cnn_only","cnn_capacity")]
B=10000
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def savej(p,x): p.write_text(json.dumps(x,indent=2,default=str))
def savedf(p,rows): pd.DataFrame(rows).to_csv(p,index=False)

# Read extracted folders or ZIP members without extracting arbitrary files.
class Source:
    def __init__(self,path,prefix=None):
        self.path=Path(path);self.prefix=prefix
        if prefix is None:
            self.z=None
            self.names={str(p.relative_to(path)) for p in Path(path).rglob('*') if p.is_file()}
        else:
            self.z=zipfile.ZipFile(path)
            self.names={n[len(prefix):] for n in self.z.namelist() if n.startswith(prefix) and not n.endswith('/')}
    def read(self,n):
        return (self.path/n).read_bytes() if self.z is None else self.z.read(self.prefix+n)
    def js(self,n): return json.loads(self.read(n))
    def df(self,n): return pd.read_csv(io.BytesIO(self.read(n)))
    def npz(self,n): return np.load(io.BytesIO(self.read(n)),allow_pickle=False)
    def describe(self): return str(self.path)+(f'::{self.prefix}' if self.z else '')
    def close(self):
        if self.z: self.z.close()

files=sorted(p for p in INPUT.rglob('*') if p.is_file())
print("INPUT FILES:",len(files),flush=True)
def locate(marker,complete_key,expected):
    candidates=[]
    for p in files:
        if p.name==marker: candidates.append(Source(p.parent))
        elif p.suffix.lower()=='.zip' and any(k in p.name.lower() for k in ['nested','integrated','handover']):
            try:
                with zipfile.ZipFile(p) as z:
                    prefixes=[n[:-len(marker)] for n in z.namelist() if PurePosixPath(n).name==marker]
                candidates.extend(Source(p,x) for x in prefixes)
            except (OSError,zipfile.BadZipFile): pass
    valid=[]
    for s in candidates:
        try:
            c=s.js(marker)
            if int(c[complete_key])==expected and c.get('all_complete') is True: valid.append(s)
            else: s.close()
        except (KeyError,ValueError,TypeError,FileNotFoundError): s.close()
    need(valid,f'No fully completed source for {marker}; attach correct dataset')
    # Multiple identical archives are acceptable, conflicting completed archives are not.
    sig=[]
    for s in valid:
        sig.append((sha(s.read('TRAINING_MANIFEST.csv')),sha(s.read('OOF_METRICS.csv')),sha(s.read('PAIRED_GROUP_BOOTSTRAP.csv'))))
    need(len(set(sig))==1,f'Conflicting completed archives for {marker}: {[s.describe() for s in valid]}')
    for s in valid[1:]: s.close()
    return valid[0]

N=locate('FINAL_NESTED_SUMMARY.json','completed_outer_jobs',180)
V=locate('SESSION_INTEGRATED_SUMMARY.json','completed_jobs',180)
print("NESTED:",N.describe(),flush=True)
print("FIXED EPOCH:",V.describe(),flush=True)

all_metrics=[];all_paired=[];source_recalls=[];source_accuracy=[];confusions=[];param_rows=[];epoch_rows=[];audits=[];source_specs=[]
def metric(c):
    d=np.diagonal(c,axis1=-2,axis2=-1);den=c.sum(-1)+c.sum(-2)
    f=np.divide(2*d,den,out=np.zeros_like(d,dtype=float),where=den>0).mean(-1)
    return np.stack([d.sum(-1)/c.sum(axis=(-1,-2)),f],axis=-1)*100

def audit_run(src,study,nested):
    print("AUDITING",study,flush=True)
    cfg=src.js('RUN_CONFIG.json' if nested else 'EXPERIMENT_CONFIG.json')
    worker_name='nested_worker.py' if nested else 'train_worker.py'
    need(sha(src.read(worker_name))==cfg['worker_sha256'],f'{study}: worker hash mismatch')
    mh='manifest_sha256' if nested else 'training_manifest_sha256'
    need(sha(src.read('TRAINING_MANIFEST.csv'))==cfg[mh],f'{study}: manifest mismatch')
    if nested: need(cfg.get('heldout_test_used') is False,'Heldout test used')
    m=src.df('TRAINING_MANIFEST.csv')
    y=m.label.to_numpy(int);f=m.fold.to_numpy(int);g=m.effective_group.astype(str).to_numpy()
    groups,gi=np.unique(g,return_inverse=True)
    need(len(m)==3627 and len(groups)==2470 and m.image_id.is_unique,'Unexpected strict cohort')
    need(m.groupby('effective_group').fold.nunique().max()==1 and not m.role.astype(str).str.upper().eq('TEST').any(),'Group or test leakage')
    names=dict(m[['label','cls']].drop_duplicates().values.tolist())
    need(set(names)==set(range(4)),'Bad labels')
    style=np.where(m.filename.astype(str).str.match(r'^\d+_(left|right)\.(jpg|jpeg|png)$',case=False),'ID-style','Other-style')
    splits={}
    for k in range(5):
        test=np.flatnonzero(f==k);train=np.flatnonzero(f!=k)
        if nested:
            with src.npz(f'inner_fold{k}.npz') as z: d={x:z[x] for x in z.files}
            need(np.array_equal(d['outer_train'],train) and np.array_equal(d['outer_val'],test),'Outer split mismatch')
            need(np.array_equal(np.sort(np.r_[d['inner_train'],d['inner_val']]),train),'Inner coverage mismatch')
            gs=[set(g[d[x]]) for x in ('inner_train','inner_val','outer_val')]
            need(not any(gs[i]&gs[j] for i in range(3) for j in range(i+1,3)),'Inner group overlap')
        else:d={'outer_train':train,'outer_val':test}
        splits[k]=d
    oof={}; params=defaultdict(set);count=0;seen=set()
    for n in sorted(src.names):
        if not n.endswith('/predictions.npz') or not n.startswith('jobs/'):continue
        parts=n.split('/')
        # V2: jobs/backbone/seed42/fold0/arm/predictions.npz
        # Nested: same pattern with /refit/ before filename.
        if nested and (len(parts)!=7 or parts[-2]!='refit'):continue
        if not nested and len(parts)!=6:continue
        _,b,seed,fold,arm=parts[:5]
        s=int(seed[4:]);k=int(fold[4:]);key=(b,s,k,arm)
        need(b in BACKBONES and s in SEEDS and k in range(5) and arm in ARMS and key not in seen,'Unexpected or duplicate job')
        seen.add(key)
        base='/'.join(parts[:5]);d=splits[k];done=src.js(base+('/refit/DONE.json' if nested else '/DONE.json'))
        need((done['backbone'],int(done['seed']),int(done['fold']),done['arm'])==key,'Wrong DONE metadata')
        params[b,arm].add(int(done['parameters']))
        if nested:
            sel=src.js(base+'/select/DONE.json');hist=src.df(base+'/select/history.csv')
            need(len(hist)==5 and np.isfinite(hist.inner_nll).all(),'Invalid inner history')
            best=int(hist.sort_values(['inner_nll','epoch']).iloc[0].epoch)
            need(best==int(sel['selected_epoch'])==int(done['epochs']),'Selected epoch mismatch')
            epoch_rows.append(dict(study=study,backbone=b,seed=s,fold=k,arm=arm,epoch=best,inner_nll=float(hist.inner_nll.min())))
        if arm=='ph_shuffled_both':
            phaseparts=[('select',('inner_train','inner_val')),('refit',('outer_train','outer_val'))] if nested else [('',('outer_train','outer_val'))]
            for phase,pp in phaseparts:
                sh=np.load(io.BytesIO(src.read(base+('/'+phase if phase else '')+'/shuffle_source_indices.npy')),allow_pickle=False)
                for x in pp:
                    ids=d[x];need(set(sh[ids])==set(ids) and np.all(sh[ids]!=ids),'Invalid shuffle partition')
        with src.npz(n) as a:
            ids=a['manifest_indices'];p=a['probabilities']
            need(np.array_equal(ids,d['outer_val']) and np.array_equal(a['labels'],y[ids]),'Prediction label/index mismatch')
            need(np.array_equal(a['image_ids'],m.image_id.astype(str).to_numpy()[ids]) and np.array_equal(a['effective_groups'],g[ids]),'Prediction ID/group mismatch')
            need(p.shape==(len(ids),4) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-4),'Invalid probability')
            o=oof.setdefault((b,s,arm),np.full((len(m),4),np.nan))
            need(np.isnan(o[ids]).all(),'Duplicate OOF rows');o[ids]=p
        count+=1
    need(count==180 and len(oof)==36,'Incomplete job grid')
    def group_cm(p,mask=None):
        if mask is None:mask=np.ones(len(y),bool)
        c=np.zeros((len(groups),16),np.int32);pred=p.argmax(1)
        np.add.at(c,(gi[mask],(y*4+pred)[mask]),1);return c.reshape(-1,4,4)
    cm={}
    old=src.df('OOF_METRICS.csv')
    def add_metrics(b,a,seed,p):
        need(np.isfinite(p).all(),'Incomplete OOF')
        v=metric(group_cm(p).sum(0))
        row=old[(old.backbone==b)&(old.arm==a)&(old.seed.astype(str)==str(seed))]
        need(len(row)==1 and np.allclose(v,row[['accuracy_pct','macro_f1_pct']].iloc[0].to_numpy(float),atol=1e-6),'Saved OOF metrics mismatch')
        all_metrics.append(dict(study=study,backbone=b,arm=a,seed=seed,n=len(y),accuracy_pct=v[0],macro_f1_pct=v[1]))
    for b in BACKBONES:
        need(params[b,'green_dual_ph']==params[b,'ph_shuffled_both']==params[b,'cnn_capacity'],'Parameter match failed')
        for a in ARMS:
            need(len(params[b,a])==1,'Parameter count unstable')
            param_rows.append(dict(study=study,backbone=b,arm=a,parameters=next(iter(params[b,a]))))
            probs=[oof[b,s,a] for s in SEEDS]
            for s,p in zip(SEEDS,probs):add_metrics(b,a,str(s),p)
            e=np.mean(probs,axis=0);saved=np.load(io.BytesIO(src.read(f'{b}_{a}_ensemble.npy')),allow_pickle=False)
            need(np.allclose(e,saved,atol=1e-6),'Ensemble mismatch')
            add_metrics(b,a,'ensemble_42,43,44',e)
            cm[b,a]=group_cm(e)
            for st in ['All','ID-style','Other-style']:
                mask=np.ones(len(y),bool) if st=='All' else style==st
                cc=group_cm(e,mask).sum(0);pp=e.argmax(1)
                source_accuracy.append(dict(study=study,backbone=b,arm=a,source_style=st,n=int(mask.sum()),classes_present=int(len(np.unique(y[mask]))),accuracy_pct=100*np.mean(pp[mask]==y[mask])))
                for i in range(4):
                    support=int(cc[i].sum())
                    source_recalls.append(dict(study=study,backbone=b,arm=a,source_style=st,cls=names[i],n=support,recall_pct=100*cc[i,i]/support if support else np.nan))
                    for j in range(4):confusions.append(dict(study=study,backbone=b,arm=a,source_style=st,true_class=names[i],predicted_class=names[j],count=int(cc[i,j])))
    prior=src.df('PAIRED_GROUP_BOOTSTRAP.csv')
    for b in BACKBONES:
        for aa,bb in PAIRS:
            ca,cb=cm[b,aa],cm[b,bb];point=metric(cb.sum(0))-metric(ca.sum(0));rng=np.random.default_rng(2026);vals=[]
            for _ in range(B//100):
                ix=rng.integers(0,len(groups),size=(100,len(groups)))
                vals.append(metric(cb[ix].sum(1))-metric(ca[ix].sum(1)))
            ci=np.percentile(np.concatenate(vals),[2.5,97.5],axis=0)
            for i,name in enumerate(['accuracy','macro_f1']):
                ref=prior[(prior.backbone==b)&(prior.baseline==aa)&(prior.alternative==bb)&(prior.metric==name)]
                need(len(ref)==1,'Archived CI missing')
                oldv=ref[['delta_pp','ci95_low_pp','ci95_high_pp']].iloc[0].to_numpy(float)
                # The older V2 bootstrap used a possibly different RNG ordering;
                # preserve its published archived CI, separately identify recomputed CI.
                if nested:need(np.allclose(oldv,[point[i],ci[0,i],ci[1,i]],atol=1e-9),'Nested paired CI mismatch')
                else:need(np.isclose(oldv[0],point[i],atol=1e-9),'V2 delta mismatch')
                all_paired.append(dict(study=study,backbone=b,baseline=aa,alternative=bb,metric=name,delta_pp=point[i],
                    ci95_low_pp=ci[0,i],ci95_high_pp=ci[1,i],archived_ci95_low_pp=oldv[1],archived_ci95_high_pp=oldv[2],
                    ci_exactly_reproduced=bool(np.allclose(oldv,[point[i],ci[0,i],ci[1,i]],atol=1e-9)),groups=len(groups),replicates=B,seeds='42,43,44'))
    audits.append(dict(study=study,source=src.describe(),jobs=count,n=len(m),groups=len(groups),verified_ensembles=12,verified_metrics=48,bootstraps=24,
                       worker_sha256=cfg['worker_sha256'],manifest_sha256=cfg[mh],heldout_test_used=False))
    source_specs.append(dict(study=study,config=cfg))
    print("VERIFIED:",study,count,"jobs, 12 ensembles",flush=True)
    return m

mn=audit_run(N,'nested_fp32',True);mv=audit_run(V,'strict_fixed_epoch',False)
need(np.array_equal(mn.image_id,mv.image_id) and np.array_equal(mn.effective_group,mv.effective_group) and np.array_equal(mn.fold,mv.fold),'Cohorts differ')
need(N.js('RUN_CONFIG.json')['feature_sha256']==V.js('EXPERIMENT_CONFIG.json')['feature_sha256'],'Feature mismatch')
savedf(OUT/'ALL_VERIFIED_OOF_METRICS.csv',all_metrics);savedf(OUT/'ALL_PAIRED_GROUP_BOOTSTRAP.csv',all_paired)
savedf(OUT/'SOURCE_STRATIFIED_ACCURACY.csv',source_accuracy);savedf(OUT/'SOURCE_STRATIFIED_CLASS_RECALL.csv',source_recalls)
savedf(OUT/'SOURCE_STRATIFIED_CONFUSION_COUNTS.csv',confusions);savedf(OUT/'PARAMETER_COUNTS.csv',param_rows);savedf(OUT/'NESTED_SELECTED_EPOCHS.csv',epoch_rows)
savej(OUT/'VERIFIED_PROTOCOLS.json',source_specs);savej(OUT/'VERIFICATION_SUMMARY.json',audits)

# Preserve exact source evidence / aggregate reports, no private patient-level manifests copied.
REF=OUT/'archived_reports';REF.mkdir()
idx=[]
def preserve_bytes(label,original,data):
    h=sha(data);name=PurePosixPath(original).name
    target=REF/f'{label}_{h[:12]}_{name}'
    if not target.exists():target.write_bytes(data)
    idx.append(dict(label=label,source=original,sha256=h,saved_file=str(target.relative_to(OUT))))
for s,label,names in [
 (V,'V2',['STRICT_DUPLICATE_SUMMARY.json','DHASH_ONLY_FAILURE_REPRODUCTION.json','ODIR_LABEL_SUMMARY.json','ODIR_EYE_LABEL_COUNTS.csv','HISTORICAL_SINGLE_EYE_PAIRED.csv','SINGLE_EYE_ARCHIVED_METRICS.csv','ORIGINAL_DEV_CLASS_STYLE_COUNTS.csv','SOURCE_CLASS_RECALL.csv','STRICT_SOURCE_CLASS_RECALL.csv','ORIGINAL_METHOD_SOURCE_HITS.csv','EXPERIMENT_CONFIG.json','train_worker.py','ENVIRONMENT_FREEZE.txt']),
 (N,'FP32',['RUN_CONFIG.json','INNER_SPLIT_COUNTS.csv','FINAL_NESTED_SUMMARY.json','nested_worker.py','environment.txt'])]:
    for name in names:
        if name in s.names:preserve_bytes(label,s.describe()+'/'+name,s.read(name))

# Historical artifacts are indexed/preserved only, not assumed equivalent to new cohorts.
report_names={'M1_zero_topology_summary.csv','M1_model_ablation.csv','M2_synthetic_positive_control.csv','M4_source_statistics_disease.csv','M4_source_statistics_source.csv','M4_PH_source_prediction.csv','M6_per_class_per_source_intervals.csv','FINAL_NESTED_ECE_CI.csv','FINAL_PER_CLASS_SOURCE_CI.csv','PAPILA_POINT_RECHECK.csv','PAPILA_RECHECK.csv','PAPILA_FINAL_AUDIT_SUMMARY.json','V3_PAPILA_FINAL_SUMMARY.json','PAPILA_FINAL_CLASS_DISTRIBUTION.csv','PAPILA_CLASS_DISTRIBUTION.csv','SEED_AGGREGATED_METRICS.csv','LEGACY_RESULT_EVIDENCE.csv','METHOD_AND_MODEL_SOURCE_EVIDENCE.csv','HISTORICAL_REPORT_INDEX.csv','FINAL_AUDIT_SUMMARY.json','ODIR_VERIFICATION.json'}
historical=[]
for p in files:
    path=str(p);low=path.lower()
    if p.name in report_names or (p.name=='PAIRED_GROUP_BOOTSTRAP.csv' and any(k in low for k in ['papila','session-4','session11','session-11'])) or (p.name in ['TRAIN_CONFIG.json','TRAINING_SUMMARY.json','COMPLETED_JOBS.csv','train_worker.py'] and 'vessel_training_verified' in low):
        if p.stat().st_size<=12*1024**2:preserve_bytes('historical',path,p.read_bytes())
    if p.suffix.lower()=='.zip' and any(k in p.name.lower() for k in ['session','audit','vessel','evidence']):
        try:
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    name=PurePosixPath(n).name;nl=n.lower()
                    if name in report_names or (name=='PAIRED_GROUP_BOOTSTRAP.csv' and any(k in (nl+' '+low) for k in ['papila','session4','session11','session-11'])):
                        if z.getinfo(n).file_size<=12*1024**2:preserve_bytes('historical',path+'::'+n,z.read(n))
        except (OSError,zipfile.BadZipFile): pass
    if p.name in ['predictions.npz','split_indices.npz','TRAINING_SUMMARY.json','TRAIN_CONFIG.json','PROTOCOL.json'] or (p.suffix=='.npz' and any(k in p.name.upper() for k in ['SINGLE_EYE','M7_NESTED','M5_'])):
        if 'edc_final_nested_fp32' not in low and 'edc_review_integrated_v2' not in low:historical.append(dict(path=path,bytes=p.stat().st_size))
savedf(OUT/'HISTORICAL_ARTIFACT_INDEX.csv',historical)
savedf(OUT/'ARCHIVED_REPORT_PROVENANCE.csv',idx)

# Search original notebook/source snippets without executing or inferring model identity.
terms=re.compile(r'SINGLE_EYE_NESTED_[AB]|M7_NESTED_[AB]|95\.812395|95\.35398|0\.95812395|0\.9535398|HistGradientBoostingClassifier|M4_source_statistics|M2_synthetic|M2_CAPACITY_CONTROL|FUSION_NORMALIZED|zero_topology|disable_topology',re.I)
hits=[]
for p in files:
    if p.suffix not in ['.ipynb','.py'] or p.stat().st_size>30*1024**2:continue
    try:
        if p.suffix=='.ipynb':
            nb=json.loads(p.read_text(errors='replace'));cells=[(i,''.join(c.get('source',[]))) for i,c in enumerate(nb.get('cells',[])) if c.get('cell_type')=='code']
        else:cells=[(0,p.read_text(errors='replace'))]
        for i,source in cells:
            lines=source.splitlines()
            for j,line in enumerate(lines):
                if terms.search(line):
                    hits.append(dict(path=str(p),cell=i,line=j+1,match=line[:1000],context='\n'.join(lines[max(0,j-12):j+13])[:10000]))
                    if len(hits)>=3000:break
            if len(hits)>=3000:break
    except (OSError,ValueError,TypeError):continue
    if len(hits)>=3000:break
savedf(OUT/'HISTORICAL_METHOD_AND_MAPPING_EXCERPTS.csv',hits)

# Vessel Session 11 values supplied by the user in the prior verified conversation.
# NOT recomputed by this notebook unless original complete raw archives are subsequently supplied.
vess=[('cnn_only',93.415978,93.307312),('vessel_ph',93.223140,93.098437),('vessel_nonph',93.471074,93.362661),('cnn_capacity',93.415978,93.305673)]
savedf(OUT/'VESSEL_SESSION11_REPORTED_REFERENCE.csv',[dict(arm=a,accuracy_pct=x,macro_f1_pct=y,n=3630,groups=2477,evidence_status='reported_session11_not_recomputed_current_run') for a,x,y in vess])
vci=[('cnn_only','vessel_ph','accuracy',-.192837,-.742579,.331677),('cnn_only','vessel_ph','macro_f1',-.208874,-.771742,.328984),('vessel_nonph','vessel_ph','accuracy',-.247934,-.688340,.194124),('vessel_nonph','vessel_ph','macro_f1',-.264224,-.719391,.194687),('cnn_capacity','vessel_ph','accuracy',-.192837,-.688909,.277471),('cnn_capacity','vessel_ph','macro_f1',-.207235,-.712477,.275691),('cnn_only','cnn_capacity','accuracy',0,-.523135,.548400),('cnn_only','cnn_capacity','macro_f1',-.001639,-.531563,.554413)]
savedf(OUT/'VESSEL_SESSION11_REPORTED_INTERVALS.csv',[dict(baseline=a,alternative=b,metric=m,delta_pp=d,ci95_low_pp=l,ci95_high_pp=h,evidence_status='reported_session11_not_recomputed_current_run') for a,b,m,d,l,h in vci])
savedf(OUT/'PAPILA_REPORTED_CONTEXT.csv',[
 dict(arm='all_healthy',n=420,healthy=333,accuracy_pct=100*333/420,sensitivity_pct=0,evidence_status='arithmetic from reported cohort'),
 dict(arm='historical_CNN',n=420,healthy=333,accuracy_pct=75.48,sensitivity_pct=58.62,evidence_status='reported_not_recomputed'),
 dict(arm='historical_PH',n=420,healthy=333,accuracy_pct=80.71,sensitivity_pct=51.72,evidence_status='reported_not_recomputed')])

# Publication-friendly forest plot, generated from the re-computed primary contrasts.
try:
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=pd.DataFrame(all_paired);p=p[(p.metric=='accuracy')&(p.baseline=='cnn_only')&(p.alternative=='green_dual_ph')]
    fig,ax=plt.subplots(figsize=(7.2,4.0))
    p=p.sort_values(['study','backbone']).reset_index(drop=True)
    ys=np.arange(len(p));ax.errorbar(p.delta_pp,ys,xerr=np.vstack([p.delta_pp-p.ci95_low_pp,p.ci95_high_pp-p.delta_pp]),fmt='o',capsize=3,color='#236b86')
    ax.axvline(0,color='0.35',linestyle='--',lw=1);ax.set_yticks(ys,[f'{r.study}: {r.backbone}' for r in p.itertuples()]);ax.invert_yaxis();ax.set_xlabel('PH − CNN accuracy (percentage points; 95% group-bootstrap CI)');ax.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'PH_vs_CNN_forest.png',dpi=220);fig.savefig(OUT/'PH_vs_CNN_forest.pdf');plt.close(fig)
except ImportError:print('matplotlib unavailable; CSVs sufficient',flush=True)

summary={
 'verified_new_jobs':360,'vessel_session11_reported_jobs':60,'total_planned_completed_across_studies':420,
 'vessel_raw_recomputed_in_this_run':False,'verified_complete_studies':2,'verified_ensemble_comparisons':len(all_paired),
 'historical_reports_preserved':len(idx),'historical_source_excerpts':len(hits),
 'legacy_exact_generating_code_verified':False,'historical_single_eye_A_B_identity_verified':False,
 'historical_methods_finalized':False,'heldout_test_predictions_generated':False,'training_performed':False,
 'note':'Nested and strict fixed-epoch results rechecked from raw aligned OOF; vessel/PAPILA reference numbers are reported, not independently recalculated here. No equivalence claim. Historical source excerpts require human verification. Distinct cohorts must not be pooled. This is a private consolidation bundle, not a public data release.'}
savej(OUT/'FINAL_PUBLICATION_EVIDENCE_SUMMARY.json',summary)
(OUT/'README.txt').write_text('Private publication-evidence consolidation. Use ALL_VERIFIED_OOF_METRICS and ALL_PAIRED_GROUP_BOOTSTRAP for new V2 and nested results. The V2 archived and recomputed intervals are separately labelled. Historical reports and user-reported vessel/PAPILA numbers require source reconciliation. No training, no new held-out predictions, no public release. Keep full original prediction archives separately; this ZIP is aggregate evidence and source excerpts only. Verify licenses/privacy before release.\n')
N.close();V.close()
ZIP=WORK/'EDC_FINAL_PUBLICATION_EVIDENCE.zip'
with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob('*')):
        if p.is_file():z.write(p,Path('EDC_FINAL_PUBLICATION_EVIDENCE')/p.relative_to(OUT))
with zipfile.ZipFile(ZIP) as z:need(z.testzip() is None,'Final ZIP integrity failure')
print(json.dumps(summary,indent=2),flush=True)
print('ZIP:',ZIP,'MiB:',round(ZIP.stat().st_size/1024**2,2),flush=True)
try:
    from IPython.display import FileLink,display
    display(FileLink(str(ZIP)))
except ImportError:pass
