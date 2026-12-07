"""Image-level interventions and cached mixed training; no invented joint offsets."""
import hashlib
import numpy as np


def rng_for(seed, identity, epoch=0):
    digest=hashlib.sha256(str(identity).encode()).digest()
    words=np.frombuffer(digest[:16],dtype='<u4').astype(np.uint64).tolist()
    return np.random.default_rng(np.random.SeedSequence([seed,epoch,*words]))


def make_event(projected,valid,size,fps,identity,settings,seed):
    rng=rng_for(seed,identity);frames=len(projected);width,height=size
    length=min(frames,max(1,int(round(rng.uniform(*settings['duration_seconds'])*fps))))
    for _ in range(30):
        start=int(rng.integers(0,frames-length+1));stop=start+length
        joints=list(rng.permutation(settings['joints']))
        for joint in joints:
            xy=projected[start:stop,joint]
            inside=(xy[:,0]>=0)&(xy[:,0]<width)&(xy[:,1]>=0)&(xy[:,1]<height)
            if not np.all(valid[start:stop,joint]&inside):continue
            torso=np.linalg.norm(projected[start:stop,[1,2]].mean(axis=1)-projected[start:stop,[7,8]].mean(axis=1),axis=-1)
            side=float(np.median(torso))*settings['occluder_side_torso_lengths']
            if not np.isfinite(side) or side<4:continue
            half=side/2;boxes=[];covered=[]
            for frame,point in zip(range(start,stop),xy):
                a,b=np.floor(point-half).astype(int);c,d=np.ceil(point+half).astype(int)
                box=[max(0,int(a)),max(0,int(b)),min(width,int(c)),min(height,int(d))]
                boxes.append(box)
                p=projected[frame]
                mask=(p[:,0]>=box[0])&(p[:,0]<box[2])&(p[:,1]>=box[1])&(p[:,1]<box[3])&valid[frame]
                covered.append(np.flatnonzero(mask).tolist())
            return {'joint':int(joint),'start':start,'stop':stop,'duration_seconds':length/fps,
                    'side_pixels':side,'boxes':boxes,'covered_joints':covered}
    raise ValueError('No valid in-image joint interval for occlusion; inspect instead of silently dropping clip')


def cover(image,box,color):
    x0,y0,x1,y1=box
    if not (0<=x0<x1<=image.shape[1] and 0<=y0<y1<=image.shape[0]):raise ValueError('Invalid occluder')
    result=image.copy();result[y0:y1,x0:x1]=color
    return result


def aggregate_pose(xy17,score17,size):
    xy=np.concatenate([xy17[:,[3,4]].mean(axis=1,keepdims=True),xy17[:,5:]],axis=1)
    score=np.concatenate([score17[:,[3,4]].min(axis=1,keepdims=True),score17[:,5:]],axis=1)
    normalized=2*xy/size[0]-np.array([1,size[1]/size[0]])
    result=np.concatenate([normalized,score[...,None]],axis=-1).astype(np.float32)
    if not np.isfinite(result).all():raise ValueError('Nonfinite detector response')
    return result


def regions(frames,event,fps,recovery_seconds):
    target=np.zeros((frames,13),bool);covered=np.zeros_like(target);recovery=np.zeros_like(target)
    a,b,j=event['start'],event['stop'],event['joint'];target[a:b,j]=True
    for frame,joints in zip(range(a,b),event['covered_joints']):covered[frame,joints]=True
    recovery[b:min(frames,b+int(round(fps*recovery_seconds))),j]=True
    return {'targeted':target,'covered':covered,'uncovered':~covered,'recovery':recovery}
