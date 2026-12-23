"""Every metric and plot from the live sessions. Run from ~/PHASE-dev3:
   .venv/bin/python results/paper_figures/scripts/make_all_analyses.py
Writes results/paper_figures/candidates/{all_metrics.csv, *.pdf, *.png}."""
import csv, glob, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
OUT="results/paper_figures/candidates"; os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times","DejaVu Serif"],"mathtext.fontset":"stix",
 "font.size":8,"axes.linewidth":0.6,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False})
COL={"no asking":"#9A9A9A","asking":"#1F6F6B","random asking":"#5E6A68","RLIF":"#C08A3E","Reward-DAgger-style":"#7E6BB0"}
NAME={"no asking":"Human decides (BC + RL)","asking":"RAIL (ours)","random asking":"Fixed-time requests","RLIF":"RLIF","Reward-DAgger-style":"Reward-DAgger-style"}
METHODS=["asking","no asking","random asking","RLIF","Reward-DAgger-style"]
OPS=["william","david","ben"]; OPL={"william":"A","david":"B","ben":"C"}; MK={"william":"o","david":"s","ben":"^"}
N={"Can":30000,"Lift":10000}; LATE={"Can":20000,"Lift":6000}
rows=[r for r in csv.DictReader(open("results/slides/headline.csv")) if r["seed"]=="42"]
def method_of(r):
    for m in METHODS[::-1]:
        if r["method"].startswith(m): return m
def find(run):
    d=glob.glob(f"results/*/*/{run}")+glob.glob(f"results/*/{run}"); return d[0]
S={}
for r in rows:
    task,p,m=r["task"],r["person"],method_of(r); d=find(r["run"])
    e=EA(d,size_guidance={"scalars":0}); e.Reload()
    tags=set(e.Tags()["scalars"]); st=np.array([x.step for x in e.Scalars("training/success")])
    g=lambda k: np.array([x.value for x in e.Scalars(k)]) if k in tags else np.full(len(st),np.nan)
    keep=st<=N[task]
    ep=dict(step=st[keep],succ=g("training/success")[keep],hs=g("training/intervention_steps")[keep],
            to=g("training/takeovers")[keep],ln=g("training/length")[keep])
    try: ev=[x for x in csv.DictReader(l for l in open(d+"/checkpoint_eval_30ep_no_person.csv") if not l.startswith("#"))]
    except FileNotFoundError: ev=[]
    S[(task,p,m)]=dict(ep=ep,ev=ev)
def first_reach(ep,thr,win=20):
    s=ep["succ"]; ch=np.cumsum(ep["hs"])
    for i in range(win-1,len(s)):
        if s[i-win+1:i+1].mean()>=thr: return ch[i], ep["step"][i]
    return np.nan,np.nan
M={}
for k,v in S.items():
    task=k[0]; ep=v["ep"]; H=ep["hs"].sum(); succ=ep["succ"].sum(); untouched=((ep["hs"]==0)&(ep["succ"]==1)).sum()
    late=[x for x in v["ev"] if int(x["step"])>=LATE[task]]
    nps=sum(int(x["successes"]) for x in late)/max(sum(int(x["episodes"]) for x in late),1) if late else np.nan
    n=len(ep["succ"]); third=ep["step"]>(2*N[task]/3)
    mm=dict(succ_per_1k_human=1000*succ/H, succ_per_1k_train=1000*succ/N[task], untouched_succ=untouched,
            untouched_per_1k_human=1000*untouched/H, untouched_rate=untouched/n, human_steps=H, human_share=H/ep["ln"].sum(),
            success_rate=succ/n, success_last_third=ep["succ"][third].mean() if third.any() else np.nan,
            no_person_success=nps, takeovers=np.nansum(ep["to"]) if not np.isnan(ep["to"]).all() else np.nan, mean_takeover_len=(H/ep["to"].sum()) if np.nansum(ep["to"])>0 else np.nan, episodes=n)
    for thr in (0.7,0.8,0.9):
        h,s=first_reach(ep,thr); mm[f"human_to_{int(thr*100)}"]=h; mm[f"env_to_{int(thr*100)}"]=s
    M[k]=mm
keys=list(next(iter(M.values())).keys())
with open(f"{OUT}/all_metrics.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["task","operator","method"]+keys)
    for (t,p,m),mm in sorted(M.items()): w.writerow([t,OPL[p],NAME[m]]+[("%.4g"%mm[k]) if not np.isnan(mm[k]) else "" for k in keys])
# ---------- curve grids ----------
def grid(xf,yf,xl,yl,fname,roll=False):
    fig,axs=plt.subplots(2,3,figsize=(6.75,3.1))
    for ri,task in enumerate(["Can","Lift"]):
        for ci,p in enumerate(OPS):
            ax=axs[ri,ci]
            for m in METHODS[::-1]:
                if (task,p,m) not in S: continue
                ep=S[(task,p,m)]["ep"]; x=xf(ep); y=yf(ep)
                ax.plot(x,y,color=COL[m],lw=1.6 if m=="asking" else 1.0,label=NAME[m])
            ax.set_title(f"{task}, op. {OPL[p]}",fontsize=7.5); ax.grid(color="#EEEEEE",lw=0.5); ax.set_axisbelow(True)
            if ri==1: ax.set_xlabel(xl)
            if ci==0: ax.set_ylabel(yl)
    h,l=axs[1,2].get_legend_handles_labels(); order=[l.index(NAME[m]) for m in METHODS if NAME[m] in l]
    fig.legend([h[i] for i in order],[l[i] for i in order],loc="lower center",ncol=5,fontsize=6.5)
    fig.tight_layout(pad=0.3,h_pad=0.6,w_pad=0.8,rect=(0,0.06,1,1)); fig.savefig(f"{OUT}/{fname}.pdf"); plt.close(fig)
cum=lambda a: np.r_[0,np.cumsum(a)]
def rolling(s,w=20): c=np.cumsum(np.r_[0,s]); return np.array([(c[i]-c[max(0,i-w)])/min(i,w) for i in range(1,len(s)+1)])
grid(lambda e: cum(e["hs"])/1000, lambda e: cum(e["succ"]), "cumulative human steps (k)","cumulative successes","curve_success_vs_human")
grid(lambda e: np.r_[0,e["step"]]/1000, lambda e: cum(e["succ"]), "training steps (k)","cumulative successes","curve_success_vs_train")
grid(lambda e: e["step"]/1000, lambda e: rolling(e["succ"]), "training steps (k)","success rate (last 20 episodes)","curve_rolling_success")
grid(lambda e: np.r_[0,e["step"]]/1000, lambda e: cum(e["hs"])/1000, "training steps (k)","cumulative human steps (k)","curve_human_vs_train")
grid(lambda e: cum(e["hs"])/1000, lambda e: cum(((e["hs"]==0)&(e["succ"]==1)).astype(float)), "cumulative human steps (k)","robot-alone successes","curve_untouched_vs_human")
grid(lambda e: cum(e["hs"])/1000, lambda e: np.r_[np.nan,rolling(e["succ"])], "cumulative human steps (k)","success rate (last 20 episodes)","curve_rolling_success_vs_human")
# ---------- ratio heatmap: RAIL / human decides ----------
HM=[("succ_per_1k_human","successes / human step",1),("succ_per_1k_train","successes / training step",1),
    ("untouched_per_1k_human","robot-alone successes / human step",1),("success_rate","training success rate",1),
    ("success_last_third","success, last third",1),("no_person_success","no-person success",1),
    ("human_steps","human steps (fewer = better)",-1),("human_to_80","human steps to 80% (fewer = better)",-1),
    ("env_to_80","training steps to 80% (fewer = better)",-1),("mean_takeover_len","mean takeover length (shorter = better)",-1)]
cols=[(t,p) for t in ["Can","Lift"] for p in OPS]
Z=np.full((len(HM),len(cols)),np.nan); T=[[""]*len(cols) for _ in HM]
for i,(k,lab,sgn) in enumerate(HM):
    for j,(t,p) in enumerate(cols):
        a=M[(t,p,"no asking")][k]; b=M[(t,p,"asking")][k]
        if np.isnan(a) and not np.isnan(b) and k.startswith(("human_to","env_to")): Z[i,j]=1.0; T[i][j]="only RAIL\nreached"; continue
        if np.isnan(a) or np.isnan(b) or a==0: T[i][j]="n/a"; continue
        r=b/a; Z[i,j]=np.log2(r**sgn); T[i][j]=("%.2f×"%r)
fig,ax=plt.subplots(figsize=(6.75,2.9))
im=ax.imshow(Z,cmap="BrBG",norm=TwoSlopeNorm(0,-1.5,1.5),aspect="auto")
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]): ax.text(j,i,T[i][j],ha="center",va="center",fontsize=6.3)
ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"{t}, op. {OPL[p]}" for t,p in cols]); ax.xaxis.tick_top()
ax.set_yticks(range(len(HM))); ax.set_yticklabels([h[1] for h in HM]); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=0.03,pad=0.01); cb.set_label("RAIL better →",fontsize=7); cb.set_ticks([])
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/ratio_heatmap_rail_vs_human.pdf"); plt.close(fig)
# ---------- cost vs outcome ----------
fig,axs=plt.subplots(1,2,figsize=(6.75,2.3))
for ax,task in zip(axs,["Can","Lift"]):
    for p in OPS:
        a=M[(task,p,"no asking")]; b=M[(task,p,"asking")]
        ax.annotate("",xy=(b["human_steps"],b["no_person_success"]),xytext=(a["human_steps"],a["no_person_success"]),arrowprops=dict(arrowstyle="->",color=COL["asking"],lw=0.8,alpha=0.7,shrinkA=4,shrinkB=4))
    for (t,p,m),mm in M.items():
        if t!=task: continue
        ax.scatter(mm["human_steps"],mm["no_person_success"],s=30,marker=MK[p],color=COL[m],edgecolor="white",lw=0.5,zorder=3)
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_: f"{v/1000:g}k")); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([1000,2000,5000,10000,20000] if task=="Can" else [1000,2000,3000,5000]); ax.set_xlabel("human steps spent"); ax.set_title(task,fontsize=8); ax.set_ylim(-0.05,1.05); ax.grid(color="#EEEEEE",lw=0.5)
axs[0].set_ylabel("final policy success\n(no person)")
h=[plt.Line2D([],[],marker="o",ls="",color=COL[m],markersize=5,label=NAME[m]) for m in METHODS]+[plt.Line2D([],[],marker=MK[p],ls="",color="#555",markersize=4.5,label=f"op. {OPL[p]}") for p in OPS]
fig.legend(handles=h,loc="center right",fontsize=6.5); fig.tight_layout(pad=0.3,w_pad=1.2,rect=(0,0,0.8,1)); fig.savefig(f"{OUT}/cost_vs_outcome.pdf"); plt.close(fig)
# ---------- bars of key metrics, all methods ----------
BAR=[("succ_per_1k_human","successes / 1k human steps"),("succ_per_1k_train","successes / 1k training steps"),("untouched_per_1k_human","robot-alone successes / 1k human steps"),
     ("no_person_success","no-person success"),("human_to_80","human steps to 80%"),("mean_takeover_len","mean takeover length (steps)")]
fig,axs=plt.subplots(2,6,figsize=(6.75,3.2))
for ri,task in enumerate(["Can","Lift"]):
    for ci,(k,lab) in enumerate(BAR):
        ax=axs[ri,ci]; ms=[m for m in METHODS if any((task,p,m) in M for p in OPS)]
        for i,m in enumerate(ms):
            vals=[(p,M[(task,p,m)][k]) for p in OPS if (task,p,m) in M and not np.isnan(M[(task,p,m)][k])]
            if not vals: ax.text(i,0,"n/a",ha="center",fontsize=5); continue
            ax.bar(i,np.mean([v for _,v in vals]),0.7,color=COL[m])
            for p,v in vals: ax.scatter(i+0.15,v,s=6,marker=MK[p],facecolor="white",edgecolor="#222",lw=0.4,zorder=3)
        ax.set_xticks([]); ax.tick_params(labelsize=6)
        if ri==0: ax.set_title(lab,fontsize=6.3)
        if ci==0: ax.set_ylabel(task)
fig.legend(handles=[plt.Rectangle((0,0),1,1,color=COL[m],label=NAME[m]) for m in METHODS],loc="lower center",ncol=5,fontsize=6.3)
fig.tight_layout(pad=0.3,h_pad=0.8,w_pad=0.4,rect=(0,0.06,1,1)); fig.savefig(f"{OUT}/bars_all_metrics.pdf"); plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))
