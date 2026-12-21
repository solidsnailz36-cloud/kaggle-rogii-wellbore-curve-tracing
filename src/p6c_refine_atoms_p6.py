"""Physical tracklets from a single exp004_v2 prediction."""
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter1d
from skimage.morphology import skeletonize
from extract_tracklets import mot, metric, p3d


def atoms(skeleton):
    pixels, graph = mot.graph(skeleton)
    degree = np.fromiter(map(len, graph), np.int16)
    core = pixels[degree >= 3]
    removed = degree >= 3
    remaining = ~removed
    for index in np.flatnonzero(remaining):
        graph[index] = [other for other in graph[index] if remaining[other]]
    seeds = [index for index in np.flatnonzero(remaining) if len(graph[index]) < 2]
    paths = []
    for start in [*seeds, *np.flatnonzero(remaining)]:
        if not remaining[start]:
            continue
        sequence = []
        current = start
        while current is not None:
            sequence.append(current)
            remaining[current] = False
            current = next((other for other in graph[current] if remaining[other]), None)
        if len(sequence) >= 2:
            paths.append(pixels[sequence])
    return paths, core, degree[removed], dict(pixels=len(pixels), core=len(core), cut=int(removed.sum()))


def orient(path):
    return path if tuple(path[0,::-1])<=tuple(path[-1,::-1]) else path[::-1]


def norm(v):
    return np.linalg.norm(v,axis=-1)


def unit(v):
    return v/np.maximum(norm(v)[:,None],1e-7)


def split_jumps(paths,cache):
    xy = np.concatenate(paths)
    lengths = list(map(len,paths))
    offsets = np.cumsum([0]+lengths)
    limit = np.repeat(offsets[1:],lengths)
    left = np.repeat(offsets[:-1],lengths)
    loc = np.arange(len(xy))
    ids = np.flatnonzero((loc-left>=8)&(limit-loc>=8))
    cols,rows = (xy+cache['windows'].delta).T
    rgb = cache['image'][rows,cols]
    sums = np.vstack((np.zeros((1,3)),rgb.cumsum(0,dtype=np.float64)))
    jump = norm(sums[ids+7]-2*sums[ids]+sums[ids-7])/7
    before = unit(xy[ids-1]-xy[ids-8])
    after = unit(xy[ids+7]-xy[ids])
    signal = np.zeros(len(xy))
    signal[ids] = jump*(.5+norm(before-after))
    peak = (signal>100)&(signal==maximum_filter1d(signal,15))
    chosen = np.flatnonzero(peak)
    chosen = chosen[np.diff(chosen,prepend=-10)>=8]
    return np.split(xy,np.union1d(offsets[1:-1],chosen))


def valley_pairs(tips,prob):
    ports = tips.reshape(-1,2)
    a,b = cKDTree(ports).query_pairs(25,output_type='ndarray').T
    keep = (a//2!=b//2)&(np.abs(ports[a,1]-ports[b,1])<=20)
    a,b = a[keep],b[keep]
    valley = np.zeros(len(a),bool)
    for step in np.arange(1,8)/8:
        x,y = np.rint(ports[a]*(1-step)+ports[b]*step).astype(int).T
        valley |= prob[y,x]<.2
    return np.column_stack((a[valley],b[valley])).astype(np.int32)


def pack(paths,core,degrees,origin,zone,cache):
    paths = [orient(path) for path in paths]
    starts = np.cumsum([0]+list(map(len,paths)),dtype=np.int32)
    length = np.diff(starts)
    xy = np.concatenate(paths)
    ends = np.column_stack((starts[:-1],starts[1:]-1))
    tips = xy[ends]
    delta = np.diff(xy,axis=0,prepend=xy[:1])
    delta[starts[:-1]] = 0
    assert np.abs(delta).max()<=1
    direction = (delta[:,0]+3*delta[:,1]).astype(np.int8)
    features = dict(zone=zone,length=length,x0y0=(tips[:,0]+origin).astype(np.int32),
                    direction=direction,valleys=valley_pairs(tips,cache['new']))
    arc = np.add.reduceat(norm(delta),starts[:-1])
    low = np.minimum.reduceat(xy,starts[:-1],axis=0)
    high = np.maximum.reduceat(xy,starts[:-1],axis=0)
    spans = high-low
    features.update(arc=arc.astype(np.float32),span=spans.astype(np.int32),
                    aspect=((1+spans[:,0])/(1+spans[:,1])).astype(np.float32))
    nearest = np.zeros(ends.shape,np.uint8)
    if len(core):
        distance,index = cKDTree(core).query(tips,p=np.inf)
        near = distance<=2
        nearest[near] = degrees[index[near]]
    features['degree'] = nearest
    features['density'] = cKDTree(tips.reshape(-1,2)).query_ball_point(tips,32,return_length=True).astype(np.uint16)
    inward = np.array([1,-1])
    first = ends+inward*np.minimum(12,length-1)[:,None]
    half = ends+inward*(np.minimum(12,length-1)//2)[:,None]
    vec = tips-xy[first]
    tangent = vec/np.maximum(norm(vec)[...,None],1e-7)
    features['tangent'] = tangent.astype(np.float16)
    u,v = xy[half]-xy[first],tips-xy[half]
    features['curvature'] = np.arctan2(u[...,0]*v[...,1]-u[...,1]*v[...,0],(u*v).sum(-1)).astype(np.float16)
    windows = cache['windows']
    image = cache['image']
    prob = cache['new'][xy[:,1],xy[:,0]]
    samples = np.column_stack((ends[:,0], (ends[:,0]+ends[:,1])//2, ends[:,1]))
    step = np.arange(12)
    first = np.minimum(np.maximum(samples-[0,6,11], ends[:,:1]), np.maximum(ends[:,:1], ends[:,1:]-11))
    indices = np.minimum(first[...,None]+step, ends[:,1:,None])
    valid = (step < length[:,None,None]).astype(np.float32)
    weight = valid / valid.sum(axis=-1, keepdims=True)
    coords = xy[indices]+windows.delta
    rgb = np.zeros((*indices.shape,3), np.float32)
    for offset in p3d.p2g.NEIGHBORS:
        positions = np.clip(coords+offset, 0, np.array(image.shape[1::-1])-1)
        rgb += image[positions[...,1], positions[...,0]]/9.
    lab = p3d.cv2.cvtColor(np.rint(rgb).astype(np.uint8).reshape(-1,12,3),p3d.cv2.COLOR_RGB2LAB).reshape(rgb.shape)
    for key,values in [('rgb',rgb),('lab',lab)]:
        block = values.astype(np.float32)
        block[~np.broadcast_to(valid.astype(bool),indices.shape)] = np.nan
        moments = [func(block,axis=2) for func in (np.nanmean,np.nanmedian,np.nanstd)]
        features[key] = np.rint(np.stack(moments,axis=2)).clip(0,255).astype(np.uint8)
    dim = next(iter(windows.data.values()))[1].shape[1]
    saved = np.empty((*samples.shape,dim), np.float16)
    tile = np.empty(samples.shape, np.int32)
    coords = xy+windows.delta
    tile_ids = (coords[:,1]//p3d.STRIDE)*65536+coords[:,0]//p3d.STRIDE
    vectors = np.empty((len(xy),dim), np.float16)
    order = np.argsort(tile_ids, kind='stable')
    for group in np.split(order, np.flatnonzero(np.diff(tile_ids[order]))+1):
        top, left = divmod(int(tile_ids[group[0]]), 65536)
        corner = np.array([left,top])*p3d.STRIDE
        flat, values = windows.data[tuple(corner)]
        local = coords[group]-corner+p3d.MARGIN
        query = local[:,1]*p3d.TILE+local[:,0]
        where = np.searchsorted(flat, query)
        assert np.array_equal(flat[where],query)
        vectors[group] = values[where]
    tile[:] = tile_ids[samples]
    mask = (tile_ids[indices] == tile[...,None])*valid
    saved[:] = np.sum(vectors[indices]*mask[...,None],axis=2)/mask.sum(axis=2)[...,None]
    absolute = xy+origin
    track = np.full(samples.shape, -1, np.int16)
    rel_x = np.zeros(samples.shape,np.float16)
    for number,rect in enumerate(zone):
        inside = ((absolute[samples]>=rect[:2])&(absolute[samples]<=rect[2:])).all(-1)
        track[inside] = number
        rel_x[inside] = (absolute[samples,0][inside]-rect[0])/max(1,rect[2]-rect[0])
    assert (track>=0).all()
    means = np.add.reduceat(prob,starts[:-1])/length
    quantiles = [np.quantile(prob[a:b],[.1,.5,.9]) for a,b in ends+[0,1]]
    features.update(track=track,rel_x=rel_x,probability=np.column_stack((means,quantiles)).astype(np.float16),
                    embedding=saved,window=tile)
    return features


def unpack(features,minimum=2):
    features = dict(features)
    code = features.pop('direction').astype(np.int32)
    dx = (code+1)%3-1
    steps = np.column_stack((dx,(code-dx)//3))
    stops = features['length'].cumsum()
    starts = stops-features['length']
    points = steps.cumsum(axis=0,dtype=np.int32)
    points += np.repeat(features.pop('x0y0')-points[starts],features['length'],axis=0)
    keep = features['length']>=minimum
    valleys = features.pop('valleys')
    zone = features.pop('zone')
    features = {key:array[keep] for key,array in features.items()}
    remap = np.cumsum(keep)-1
    retained = valleys[keep[valleys//2].all(1)]
    features.update(valleys=2*remap[retained//2]+retained%2,zone=zone,
                    paths=[points[a:b] for a,b in zip(starts[keep],stops[keep])])
    return features


def load(path,minimum=2):
    with np.load(path,allow_pickle=False) as data:
        return unpack(data,minimum)


