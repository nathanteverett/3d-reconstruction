"""Expose the saved E03 combined condition in Motion Study without new inference."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from motion_tool import library,motion_file
from motion_tool.paths import library_dir
from motion_tool.skeleton import JOINTS,EDGES

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'experiments/E03/cache/app_preview'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--install',action='store_true');args=parser.parse_args()
    source=ROOT/'IMG_6066.MOV';cache=ROOT/'experiments/E03/cache/personal.npz'
    cfg=json.loads((ROOT/'experiments/E03/config.json').read_text())
    original=library.resolve('77c408353c53e3bf')
    assert library.file_sha256(source)==original['source_sha256']
    original_doc=library.load_motion(original['id']).doc
    with np.load(cache,allow_pickle=False) as z:
        pred=z['prediction_both'];x=z['input_both'];t=z['timestamps'];size=z['image_size']
    assert pred.shape==x.shape==(898,13,3) and np.isfinite(pred).all() and np.isfinite(x).all()
    xy=(x[...,:2]+[1,size[1]/size[0]])*size[0]/2
    model={'name':'e03-kalman-gate','label':'E03 · Kalman + gate · E02 reconstruction','is_reconstruction':True,
           'checkpoint_sha256':cfg['checkpoint_sha256'],'condition':'both','input_filter':cfg['filter'],
           'source_run':'cyqpsuzz','context_frames':27,'aggregation':'mean over overlapping complete windows'}
    identity=hashlib.sha256((original['source_sha256']+'E03:both:'+library.file_sha256(cache)).encode()).hexdigest()[:16]
    doc=motion_file.build(t=t,joints=JOINTS,edges=EDGES,clip=original_doc['clip'],
        producer={**original_doc['producer'],'model':model},positions=motion_file.native_to_file_axes(pred),image_2d=xy,
        extra_limits=['E03 experimental Kalman + outlier gate on 2D inputs; unchanged E02 3D weights. This setting did not improve full-validation accuracy.'])
    folder=OUT/identity;folder.mkdir(parents=True,exist_ok=True);motion_file.write(folder/'motion.json',doc)
    summary={**original,'id':identity,'title':'IMG_6066 · E03 Kalman + gate','created':datetime.now(timezone.utc).isoformat(timespec='seconds'),
             'model':{k:model[k] for k in ['name','label','is_reconstruction']}}
    (folder/'clip.json').write_text(json.dumps(summary,indent=2)+'\n')
    thumb=library.clip_dir(original['id'])/'thumb.jpg'
    if thumb.exists():shutil.copyfile(thumb,folder/'thumb.jpg')
    loaded=motion_file.read(folder/'motion.json')
    np.testing.assert_allclose(loaded.positions,motion_file.native_to_file_axes(pred),atol=.00005001,rtol=0)
    np.testing.assert_allclose(loaded.image_2d,xy,atol=.050001,rtol=0)
    result={'clip_id':identity,'source_cache_sha256':library.file_sha256(cache),'condition':'both','frames':len(t),
            'source_video_referenced_in_place':str(source),'model_or_video_copied':False,
            'position_rounding_max_error_m':float(np.max(np.abs(loaded.positions-motion_file.native_to_file_axes(pred))))}
    if args.install:
        destination=library_dir()/identity
        if destination.exists():
            assert library.file_sha256(destination/'motion.json')==library.file_sha256(folder/'motion.json')
        else:shutil.copytree(folder,destination)
        result['installed_library_folder']=str(destination)
    (OUT/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
