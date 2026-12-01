"""A01 follow-up: head definitions and ideal projection geometry, not detector accuracy."""
import json
import numpy as np
from inspect_samples import load_clips, project, ROOT

results=[]
for clip in load_clips():
    names=clip['meta']['keypoint_name']
    ears=clip['raw'][:,[names.index('L_Tragion'),names.index('R_Tragion')],:]
    midpoint=ears.mean(axis=1)
    delta=np.linalg.norm(project(ears,clip['meta']).mean(axis=1)-project(midpoint,clip['meta']),axis=1)
    width=np.linalg.norm(ears[:,0]-ears[:,1],axis=1)
    row={
        'clip':clip['stats']['clip'],'frames':len(ears),
        'perspective_midpoint_difference_px':{'median':float(np.median(delta)),'p95':float(np.quantile(delta,.95)),'max':float(delta.max())},
        'ear_marker_separation_mm':{'median':float(np.median(width)),'min':float(width.min()),'max':float(width.max())},
    }
    if 'EARC' in names:
        row['midpoint_vs_EARC_max_distance_mm']=float(np.linalg.norm(midpoint-clip['raw'][:,names.index('EARC')],axis=1).max())
    results.append(row)
out={
    'method':'Pinhole projection using supplied calibration: compare mean projected left/right tragion landmarks with projection of their 3D midpoint. Ideal annotation projections, not detector outputs.',
    'limitation':'The 160.8 mm separation is near-constant across sampled clips, suggesting a model convention. This does not independently establish anatomical ear placement. The skating source documents markerless Theia3D capture.',
    'skating_provenance':'https://github.com/ryota-skating/FS-Jump3D/blob/main/README.md',
    'clips':results,
}
(ROOT/'head_midpoint_check.json').write_text(json.dumps(out,indent=2))
print('Maximum ideal midpoint projection difference (px):',max(x['perspective_midpoint_difference_px']['max'] for x in results))
