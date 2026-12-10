"""Results figures v2. Run from ~/PHASE-dev3:
   .venv/bin/python results/paper_figures/scripts/make_results_figs.py"""
import csv, glob, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
OUT="results/paper_figures/candidates"
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times","DejaVu Serif"],"mathtext.fontset":"stix",
 "font.size":8,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False})
COL={"no asking":"#9A9A9A","asking":"#1F6F6B","random asking":"#5E6A68","RLIF":"#C08A3E","Reward-DAgger-style":"#7E6BB0"}
NAME={"no asking":"Human decides (BC + RL)","asking":"RAIL (ours)","random asking":"Fixed-time requests","RLIF":"RLIF","Reward-DAgger-style":"Reward-DAgger-style"}
SHORT={"no asking":"Human\ndecides","asking":"RAIL","random asking":"Fixed-\ntime","RLIF":"RLIF","Reward-DAgger-style":"Reward-\nDAgger"}
OPS=["william","david","ben"]; OPL={"william":"A","david":"B","ben":"C"}; MK={"william":"o","david":"s","ben":"^"}
N={"Can":30000,"Lift":10000}
rows=list(csv.DictReader(open("results/slides/headline.csv")))
def row(p,t,m):
    for r in rows:
        if r["person"]==p and r["task"]==t and r["method"].startswith(m) and r["seed"]=="42": return r
def metrics(r,task): return float(r["successes_per_1k_human_steps"]), 1000*int(r["successes"])/N[task]
def gm(x): return float(np.exp(np.mean(np.log(x))))
BASE=["RLIF","Reward-DAgger-style"]
# ---------- 1. Normalized ratio bars ----------
fig,axs=plt.subplots(1,2,figsize=(3.25,1.95),sharey=True)
meths=["asking","RLIF","Reward-DAgger-style"]
for ax,task in zip(axs,["Lift","Can"]):
    w=0.36
    for j,(mi,lab,hatch) in enumerate([(0,"per human step",None),(1,"per training step","////")]):
        for i,m in enumerate(meths):
            ratios=[]
            for p in OPS:
                r=row(p,task,m); b=row(p,task,"no asking")
                if r is None: continue
                ratios.append((p,metrics(r,task)[mi]/metrics(b,task)[mi]))
            x=i+(-w/2 if j==0 else w/2); g=gm([v for _,v in ratios])
            ax.bar(x,g,w,color=COL[m],alpha=1.0 if j==0 else 0.45,edgecolor=COL[m],lw=0.6)
            for p,v in ratios: ax.scatter(x+0.12,v,s=7,marker=MK[p],facecolor="white",edgecolor="#222",lw=0.5,zorder=3)
            ax.text(x-0.02,g+0.05,r"%.2f$\times$"%g if g<1 else r"%.1f$\times$"%g,ha="center",va="bottom",fontsize=5.6,zorder=4,bbox=dict(boxstyle="square,pad=0.05",fc="white",ec="none",alpha=0.85))
    ax.axhline(1,color="#333",lw=0.7,ls="--",zorder=0)
    ax.set_xticks(range(len(meths))); ax.set_xticklabels([SHORT[m] for m in meths],fontsize=6.8); ax.tick_params(axis="x",length=0)
    ax.set_title(task+(" (3 operators)" if task=="Lift" else " (baselines: op. A)"),fontsize=7.5)
    ax.set_ylim(0,2.9)
axs[0].set_ylabel("efficiency relative to\nhuman decides")
from matplotlib.patches import Patch
axs[1].legend(handles=[Patch(facecolor="#777"),Patch(facecolor="#777",alpha=0.45)],labels=["per human step","per training step"],loc="upper right",fontsize=6,handlelength=1.2)
fig.tight_layout(pad=0.3,w_pad=0.6); fig.savefig(f"{OUT}/ratio_vs_baseline.pdf"); plt.close(fig)
# ---------- 2. Efficiency plane ----------
fig,axs=plt.subplots(1,2,figsize=(6.75,2.35))
for ax,task in zip(axs,["Can","Lift"]):
    allm=["no asking","asking","random asking","RLIF","Reward-DAgger-style"]
    for p in OPS:
        a=row(p,task,"no asking"); b=row(p,task,"asking")
        (ya,xa),(yb,xb)=metrics(a,task),metrics(b,task)
        ax.annotate("",xy=(xb,yb),xytext=(xa,ya),arrowprops=dict(arrowstyle="->",color="#1F6F6B",lw=0.8,alpha=0.7,shrinkA=4,shrinkB=4))
    for m in allm:
        for p in OPS:
            r=row(p,task,m)
            if r is None: continue
            y,x=metrics(r,task)
            ax.scatter(x,y,s=34 if m=="asking" else 26,marker=MK[p],color=COL[m],edgecolor="white",lw=0.5,zorder=3)
    ax.set_yscale("log"); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel("successes per 1,000 training steps  (cost of supervision)")
    ax.set_title(task,fontsize=8); ax.grid(color="#EEEEEE",lw=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel("successes per 1,000 human steps\n(cost of control)")
for a,(t) in zip(axs,["Can","Lift"]):
    if t=="Can": a.set_yticks([3,5,10,20,50]); a.set_yticklabels(["3","5","10","20","50"])
    else: a.set_yticks([20,50,100]); a.set_yticklabels(["20","50","100"])
h=[plt.Line2D([],[],marker="o",ls="",color=COL[m],markersize=5,label=NAME[m]) for m in ["no asking","asking","random asking","RLIF","Reward-DAgger-style"]]
h+=[plt.Line2D([],[],marker=MK[p],ls="",color="#555",markersize=4.5,label=f"op. {OPL[p]}") for p in OPS]
fig.legend(handles=h,loc="center right",fontsize=6.5,bbox_to_anchor=(1.0,0.55))
fig.tight_layout(pad=0.3,w_pad=1.2,rect=(0,0,0.8,1)); fig.savefig(f"{OUT}/efficiency_plane.pdf"); plt.close(fig)
# ---------- 3. Learning curves, all methods (same plot as curve_success_vs_human in make_all_analyses.py) ----------
KEY={"no asking":"bcall","asking":"stuck","random asking":"randomask","RLIF":"rlif","Reward-DAgger-style":"rewarddagger"}
def curve(r,task):
    run=r["run"]; d=glob.glob(f"results/*/*/{run}")+glob.glob(f"results/*/{run}")
    e=EA(d[0],size_guidance={"scalars":0}); e.Reload()
    st=np.array([x.step for x in e.Scalars("training/success")]); su=np.array([x.value for x in e.Scalars("training/success")])
    hs=np.array([x.value for x in e.Scalars("training/intervention_steps")]); m=st<=N[task]
    return np.cumsum(hs[m]),np.cumsum(su[m])
fig,axs=plt.subplots(2,3,figsize=(6.75,3.1))
for ri,task in enumerate(["Can","Lift"]):
    for ci,p in enumerate(OPS):
        ax=axs[ri,ci]
        for m in ["Reward-DAgger-style","RLIF","random asking","no asking","asking"]:
            r=row(p,task,m)
            if r is None: continue
            h,s=curve(r,task); ax.plot(np.r_[0,h]/1000,np.r_[0,s],color=COL[m],lw=1.6 if m=="asking" else 1.1,label=NAME[m])
        ax.set_title(f"{task}, op. {OPL[p]}",fontsize=7.5); ax.grid(color="#EEEEEE",lw=0.5); ax.set_axisbelow(True)
        if ri==1: ax.set_xlabel("cumulative human steps (k)")
        if ci==0: ax.set_ylabel("cumulative successes")
hh,ll=axs[1,2].get_legend_handles_labels(); order=[ll.index(NAME[m]) for m in ["asking","no asking","random asking","RLIF","Reward-DAgger-style"] if NAME[m] in ll]
fig.legend([hh[i] for i in order],[ll[i] for i in order],loc="lower center",ncol=5,fontsize=6.5,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(pad=0.3,h_pad=0.6,w_pad=0.8,rect=(0,0.06,1,1)); fig.savefig(f"{OUT}/learning_curves_all.pdf"); plt.close(fig)
# ---------- 4. Timing control ----------
fig,axs=plt.subplots(1,2,figsize=(3.25,1.7))
for ax,(mi,lab) in zip(axs,[(0,"per 1k human steps"),(1,"per 1k training steps")]):
    ms=["no asking","random asking","asking"]; vals=[metrics(row("ben","Lift",m),"Lift")[mi] for m in ms]
    ax.bar(range(3),vals,0.62,color=[COL[m] for m in ms])
    for i,v in enumerate(vals): ax.text(i,v*1.02,f"{v:.1f}",ha="center",va="bottom",fontsize=6.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Human\ndecides","Fixed-time\nrequests","RAIL"],fontsize=6.5); ax.tick_params(axis="x",length=0)
    ax.set_title("successes "+lab,fontsize=7); ax.grid(axis="y",color="#EEEEEE",lw=0.5); ax.set_axisbelow(True)
    ax.set_ylim(0,max(vals)*1.18)
fig.tight_layout(pad=0.3,w_pad=0.8); fig.savefig(f"{OUT}/timing_control.pdf"); plt.close(fig)
print("done")
