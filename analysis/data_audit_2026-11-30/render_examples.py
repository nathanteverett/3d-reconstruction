"""Curated views of measured sample properties, keeping source annotations unchanged."""
from inspect_samples import *
from matplotlib.lines import Line2D
import csv
import hashlib

clips=load_clips()
byname={(c['path'].parent.parent.name,c['path'].stem):c for c in clips}
skate=byname['train_set','Axel_10_cam_1']
run=byname['train_set','Running_0_cam_2']
discus=byname['train_set','Discus_10_cam_1']
plt.rcParams.update({'font.size':11,'axes.titlesize':12,'figure.facecolor':'#f5f7fa'})
hedges=[(0,1),(1,2),(2,3),(0,4),(4,5),(5,6),(0,7),(7,8),(8,9),(9,10),(8,11),(11,12),(12,13),(8,14),(14,15),(15,16)]

fig=plt.figure(figsize=(13,9),layout='constrained')
grid=fig.add_gridspec(2,3,height_ratios=[1.5,1])
for col,(c,t,title) in enumerate([(skate,81,'Skating: airborne turn'),(run,42,'Running: front camera'),(discus,197,'Discus: fast arm motion')]):
    ax=fig.add_subplot(grid[0,col]);draw(ax,c,t,crop=True)
    ax.set_title(title+'\n'+c['path'].stem+f' · frame {t}',pad=10)
    ax=fig.add_subplot(grid[1,col],projection='3d')
    pose=(c['h'][t]-c['h'][t,0])/1000
    for a,b in hedges: ax.plot(*pose[[a,b]].T,color='#167f9a',lw=2)
    ax.scatter(*pose.T,s=13,c='#12516a')
    ax.set_xlim(-.8,.8);ax.set_ylim(-.8,.8);ax.set_zlim(-1,.9)
    ax.view_init(elev=15,azim=55)
    ax.set_xlabel('X (m)',labelpad=1);ax.set_ylabel('Y (m)',labelpad=1);ax.set_zlabel('Z (m)',labelpad=1)
    ax.set_box_aspect([1,1,1.2]);ax.tick_params(labelsize=8)
    ax.set_title('Supplied 3D skeleton · 17 H36M joints',fontsize=10,pad=0)
fig.suptitle('Actual labeled AthletePose3D samples — no model predictions',fontsize=17,fontweight='bold')
fig.legend(handles=[Line2D([0],[0],color='#00b8cf',marker='o',label='Supplied 2D body labels'),Line2D([0],[0],color='#ffb000',marker='o',ls='',label='Supplied COCO slot 0 (proxy)'),Line2D([0],[0],color='#ff4fbc',marker='x',ls='',label='Raw ear-region midpoint (derived)')],loc='outside lower center',ncol=3,fontsize=10,frameon=False)
fig.savefig(OUT/'labeled_examples.png',dpi=140,bbox_inches='tight');plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(12,10),layout='constrained')
draw(axes[0,0],skate,95,crop=True)
uv=skate['uv'][95]
axes[0,0].scatter(uv[[5,6],0],uv[[5,6],1],s=130,facecolors='none',edgecolors='#f34832',linewidths=2)
shoulder2d=float(np.linalg.norm(uv[5]-uv[6]))
shoulder3d=float(np.linalg.norm(skate['mapped'][95,5]-skate['mapped'][95,6]))
axes[0,0].set_title(f'A · Depth ambiguity / overlap\nShoulders: {shoulder2d:.2f} px apart, {shoulder3d:.0f} mm apart in 3D',fontweight='bold')
draw(axes[0,1],skate,0,crop=True)
axes[0,1].axvline(1919,color='#f34832',lw=3)
axes[0,1].scatter(*skate['uv'][0,10],s=140,facecolors='none',edgecolors='#f34832',lw=2)
axes[0,1].set_title('B · Tight image boundary\nRight wrist only 3.31 px from the last image column',fontweight='bold')
draw(axes[1,0],run,76,crop=False,raw_rotation=True,head=False)
axes[1,0].set_title('C · Wrong overlay if rotation is ignored\nUnchanged stored 2D coordinates on the decoded video',fontweight='bold',color='#b52c23')
draw(axes[1,1],run,76,crop=False,head=False)
axes[1,1].set_title('D · Apply the recorded 90° rotation\nSame frame and labels, correct coordinate convention',fontweight='bold',color='#12644e')
fig.suptitle('Edge cases from the actual samples',fontsize=17,fontweight='bold')
fig.supxlabel('A–B: train/S1/Axel_10_cam_1, frames 95 and 0.   C–D: train/S3/Running_0_cam_2, frame 76.\nThe deliberately wrong overlay in C demonstrates a preprocessing error; it is not evidence of corrupt 3D labels.',fontsize=10)
fig.savefig(OUT/'edge_cases.png',dpi=140,bbox_inches='tight');plt.close(fig)

# A direct textual excerpt, including NaN slots, preserved as a small reviewable CSV.
with (ROOT/'label_excerpt.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow(['clip','frame','slot','name','u_px','v_px'])
    for j in [0,1,2,3,4,5,6,9,10]:
        u,v=skate['coco'][0,j]
        writer.writerow(['train/S1/Axel_10_cam_1',0,j,NAMES[j],str(round(float(u),3)),str(round(float(v),3))])

out={'scope':'Five selected clips, 1119 frame-views; no full-release claim',
     'clips':[c['stats'] for c in clips],
     'edge_case_measurements':{'skating_frame95_shoulders_px':shoulder2d,'skating_frame95_shoulders_mm':shoulder3d,'skating_frame0_right_wrist_distance_to_last_column_px':float(1919-skate['coco'][0,10,0])},
     'versions':{'numpy':np.__version__,'opencv':cv2.__version__,'matplotlib':matplotlib.__version__},
     'source_repository_revision':'2db1f8d1b5878c081a07322e290e83cacd1003b9',
     'camera_file_sha256':hashlib.sha256((ROOT/'reference/cam_param.json').read_bytes()).hexdigest()}
(ROOT/'sample_audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out['edge_case_measurements'],indent=2))
print('outputs: labeled_examples.png, edge_cases.png, label_excerpt.csv, sample_audit.json')
