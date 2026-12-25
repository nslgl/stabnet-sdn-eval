"""Draws Figures 2, 3 and 5 of the paper. Run from this folder: python make_figs.py
Figure 4 and Figures S1-S6 are produced by stabnet_pipeline.py / stabnet_revision.py."""
import os
import matplotlib; matplotlib.use("svg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
    "svg.fonttype":"none","axes.edgecolor":"#555","axes.labelcolor":"#222","xtick.color":"#555","ytick.color":"#555"})
BLUE,ORANGE,GREEN,AMBER,GRAY="#2a6fdb","#e8702a","#10a37f","#f2b134","#bdbdbd"

# ---------- Figure 2: protocols ----------
TR,VA,TE,PG="#2a6fdb","#f2b134","#e8702a","#d9d9d9"
fig,axs=plt.subplots(4,1,figsize=(7.2,4.6))
def bar(ax,segs,y=0,h=0.6):
    for x0,x1,c,lab in segs:
        hatch="////" if c==PG else None
        ax.add_patch(Rectangle((x0,y),x1-x0,h,facecolor=c,edgecolor="white" if c!=PG else "#999",lw=0.8,hatch=hatch))
        if lab: ax.text((x0+x1)/2,y+h/2,lab,ha="center",va="center",fontsize=8,color="white" if c in (TR,TE) else "#222")
def setup(ax,title,xmax=100):
    ax.set_xlim(-1,xmax+1); ax.set_ylim(-0.25,0.85); ax.axis("off")
    ax.text(-1,0.78,title,fontsize=9,fontweight="bold",va="bottom")
g=2
ax=axs[0]; setup(ax,"(a) Purged blocked cross-validation (fold f = 1 of 5)")
bar(ax,[(0,20-g,TR,"train"),(20-g,20,PG,""),(20,40,TE,"test (block f)"),(40,60,VA,"validation (block f+1)"),(60,60+g,PG,""),(60+g,100,TR,"train")])
ax=axs[1]; setup(ax,"(b) Expanding window (k = 3; k = 2, 3, 4)")
bar(ax,[(0,40-g,TR,"train (blocks 0 … k−2)"),(40-g,40,PG,""),(40,60-g,VA,"validation (k−1)"),(60-g,60,PG,""),(60,80,TE,"test (k)"),(80,100,"#f4f4f4","unused")])
ax=axs[2]; setup(ax,"(c) Forward temporal split (65 / 15 / 20)")
bar(ax,[(0,65,TR,"train"),(65,65+g,PG,""),(65+g,80+g,VA,"validation"),(80+g,80+2*g,PG,""),(80+2*g,100,TE,"test")])
ax=axs[3]; setup(ax,"(d) Independent session (SDN-MV only)")
bar(ax,[(0,41,TR,"train (85%)"),(41,48.5,VA,"val.")]); bar(ax,[(51.5,100,TE,"test: entire second session")])
ax.text(24,-0.18,"session 1",ha="center",fontsize=8,color="#555"); ax.text(76,-0.18,"session 2 (recorded separately)",ha="center",fontsize=8,color="#555")
for a in axs[:3]:
    a.annotate("",xy=(100,-0.12),xytext=(0,-0.12),arrowprops=dict(arrowstyle="->",color="#777",lw=0.8))
    a.text(50,-0.24,"time order within each class",ha="center",fontsize=7.5,color="#777")
h=[Rectangle((0,0),1,1,fc=c,ec="#999" if c==PG else c,hatch="////" if c==PG else None) for c in (TR,VA,TE,PG)]
fig.legend(h,["training","validation (early stopping)","test","purge gap (2% of each class)"],loc="lower center",ncol=4,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.05,1,1),h_pad=0.6); fig.savefig("Figure2_protocols.svg",bbox_inches="tight")

# ---------- Figure 3: leakage components ----------
d=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "revision", "tables", "R4_leakage_components.csv"))
cols=["A_label+ids","B_ids","C_clean","D_clean_dedup","E_clean_blocked","F_clean_dedup_blocked"]
labs=list("ABCDEF")
order=["SD-SCADA","SDN-MV","SD-VANET","InSDN"]
mc={"RandomForest":BLUE,"XGBoost":GREEN,"sTAB-Net":ORANGE}; mk={"RandomForest":"o","XGBoost":"^","sTAB-Net":"s"}
fig,axs=plt.subplots(1,4,figsize=(7.4,2.8),sharey=True)
for ax,ds in zip(axs,order):
    for m in mc:
        r=d[(d.dataset_disp==ds)&(d.model==m)].iloc[0]
        mu=[];sd=[]
        for c in cols:
            v=r[c]
            if isinstance(v,str): a,b=v.split("±"); mu.append(float(a)); sd.append(float(b))
            else: mu.append(np.nan); sd.append(np.nan)
        x=np.arange(6)+{"RandomForest":-0.12,"XGBoost":0,"sTAB-Net":0.12}[m]
        ax.errorbar(x,mu,yerr=sd,color=mc[m],marker=mk[m],ms=4.5,lw=1.6,capsize=2,elinewidth=0.8,label=m.replace("RandomForest","Random forest"))
    ax.axvspan(3.5,5.5,color="#f3f3f3",zorder=0)
    ax.set_xticks(range(6)); ax.set_xticklabels(labs,fontsize=8); ax.set_title(ds,fontsize=9,fontweight="bold")
    ax.set_ylim(0.1,1.06); ax.grid(axis="y",color="#e6e6e6",lw=0.6); ax.set_xlim(-0.5,5.5)
axs[0].set_ylabel("Macro-F1")
[a.text(4.5,1.035,"time-aware",ha="center",fontsize=6.5,color="#777") for a in axs]
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(0.5,1.04))
fig.tight_layout(rect=(0,0,1,0.94)); fig.savefig("Figure3_leakage_components.svg",bbox_inches="tight")

# ---------- Figure 5: efficiency ----------
lat={"sTAB-Net":2.96,"FT-Transformer":2.91,"TabM":0.85,"RealMLP":75.23,"ResMLP":1.30,"DeepMLP":0.22,"SCARF-MLP":0.14,
     "WinTransformer":2.71,"WinGRU":0.79,"LogReg":0.15,"RandomForest":69.96,"XGBoost":0.60,"LightGBM":1.35,"CatBoost":0.80}
f1={"sTAB-Net":.784,"FT-Transformer":.788,"TabM":.790,"RealMLP":.821,"ResMLP":.784,"DeepMLP":.759,"SCARF-MLP":.771,
    "WinTransformer":.772,"WinGRU":.782,"LogReg":.785,"RandomForest":.803,"XGBoost":.798,"LightGBM":.793,"CatBoost":.798}
fam={"sTAB-Net":"att","FT-Transformer":"att","WinTransformer":"att","TabM":"mlp","RealMLP":"mlp","ResMLP":"mlp","DeepMLP":"mlp",
     "SCARF-MLP":"mlp","WinGRU":"mlp","LogReg":"tree","RandomForest":"tree","XGBoost":"tree","LightGBM":"tree","CatBoost":"tree"}
sty={"att":(BLUE,"o","Attention-based"),"mlp":(ORANGE,"s","MLP / recurrent"),"tree":(GREEN,"^","Tree ensembles / linear")}
off={"sTAB-Net":(7,-6),"FT-Transformer":(6,4),"WinTransformer":(6,-4),"TabM":(-6,6,"right"),"RealMLP":(-6,-4,"right"),"ResMLP":(6,-9),
     "DeepMLP":(6,-3),"SCARF-MLP":(6,-9),"WinGRU":(-6,-10,"right"),"LogReg":(6,3),"RandomForest":(-6,-4,"right"),"XGBoost":(-6,4,"right"),
     "LightGBM":(6,2),"CatBoost":(6,5)}
fig,ax=plt.subplots(figsize=(5.6,3.6))
for k,(c,m,l) in sty.items():
    ms=[n for n in lat if fam[n]==k]
    ax.scatter([lat[n] for n in ms],[f1[n] for n in ms],c=c,marker=m,s=46,edgecolors="white",linewidths=0.8,label=l,zorder=3)
for n in lat:
    o=off[n]; ha=o[2] if len(o)>2 else "left"
    ax.annotate(n,(lat[n],f1[n]),xytext=o[:2],textcoords="offset points",fontsize=7.5,ha=ha,va="center",
                fontweight="bold" if n=="sTAB-Net" else "normal",color="#222")
ax.set_xscale("log"); ax.set_xlim(0.09,200); ax.set_ylim(0.75,0.83)
ax.set_xlabel("Single-sample CPU latency (ms, log scale; InSDN)"); ax.set_ylabel("Mean macro-F1 (blocked CV, 4 datasets)")
ax.grid(color="#e6e6e6",lw=0.6); ax.legend(frameon=False,fontsize=8,loc="upper left")
fig.tight_layout(); fig.savefig("Figure5_efficiency.svg",bbox_inches="tight")
