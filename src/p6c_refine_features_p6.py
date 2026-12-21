import numpy as np
from graph_solver_v2 import candidates, endpoints, norm
from p4a2_oracle import assign, valley_keys
from experiment import CONFIG, metric


def key(a,b,n):
    return np.minimum(a,b).astype(np.int64)*(2*n)+np.maximum(a,b)


def targets(pack,edges,truth):
    # The sampled part index follows original JSON nulls, even for a one-pixel break.
    assignment = assign(pack,truth)
    labels = assignment['labels']
    ranks = assignment['rank'].ravel()
    n = len(labels)
    link = np.full(2*n,-1,np.int32)
    bridges = np.zeros(2*n,bool)
    for chain in assignment['groups']:
        if len(chain)<2:
            continue
        parts = truth[labels[chain[0]//2]]
        stops = np.cumsum([len(metric._sample(p)) for p in parts])
        leave = np.asarray(chain[:-1])^1
        enter = np.asarray(chain[1:])
        same_part = np.searchsorted(stops,ranks[leave],'right')==np.searchsorted(stops,ranks[enter],'right')
        link[leave],link[enter] = enter,leave
        bridges[leave] = bridges[enter] = same_part
    a,b = edges.T
    positive = link[a]==b
    return labels>=0,positive,positive&bridges[a]


def node_features(p):
    length = p['length']
    emb = p['embedding'].astype('f')
    mag = norm(emb)
    gated = p['window'][:,0]==p['window'][:,2]
    features = [p['probability'],np.log1p(p['arc']),np.log1p(length),np.log1p(p['span']),
                np.log(p['aspect']),p['degree'],np.log1p(p['density']),p['curvature'],p['rel_x'],
                mag,np.ptp(mag,axis=1),gated*norm(emb[:,0]-emb[:,2]),gated]
    for space in ('rgb','lab'):
        values = p[space].astype('f')
        features += [values.mean(1).reshape(len(length),9),np.ptp(values[:,:,1],axis=1)]
    out = np.column_stack(features).astype('f')
    assert np.isfinite(out).all()
    return out


def appearance(rgb):
    brightness = rgb.max(1)
    saturation = np.ptp(rgb,axis=1)/np.maximum(brightness,1)
    return np.column_stack((brightness,saturation))


def cosine(x,y):
    return (x*y).sum(1)/np.maximum(norm(x)*norm(y),1.e-6)


class EdgeFeatures:
    def __init__(self,p):
        self.p = p
        self.n = len(p['length'])
        self.xy = endpoints(p).astype('f')
        self.tangent = p['tangent'].astype('f').reshape(-1,2)
        self.curve = p['curvature'].astype('f').ravel()
        self.emb = p['embedding'][:,::2].reshape(-1,p['embedding'].shape[-1]).astype('f')
        self.windows = p['window'][:,::2].ravel()
        self.tracks = p['track'][:,::2].ravel()
        self.rel = p['rel_x'][:,::2].astype('f').ravel()
        self.low = np.fromiter((v[:,1].min() for v in p['paths']),'f')
        self.high = self.low+p['span'][:,1]
        self.valleys = valley_keys(p)
        self.colors = []
        for name in ('rgb','lab'):
            samples = p[name].astype('f')
            ends = samples[:,::2,1].reshape(-1,3)
            whole = np.median(samples[:,:,1],axis=1)
            std = samples[:,::2,2].reshape(-1,3)
            self.colors.append((ends,whole,std))
        self.hsv = appearance(self.colors[0][0])
        mid = p['track'][:,1]
        depth = self.xy[::2,1]+self.xy[1::2,1]
        order = np.lexsort((self.xy[::2,0],depth,mid))
        self.index = np.argsort(order).astype('f')
        prev,nxt = order[:-1],order[1:]
        over = np.maximum(0,self.high[prev]-self.low[nxt])*(mid[prev]==mid[nxt])
        amount = np.bincount(mid[prev],weights=over,minlength=len(p['zone']))
        mass = np.bincount(mid,weights=1+p['span'][:,1],minlength=len(p['zone']))
        self.crowd = (amount/np.maximum(mass,1)).astype('f')[mid]
        self.support = np.column_stack((p['degree'].ravel(),np.log1p(p['density']).ravel(),
                                        np.repeat(p['probability'],2,axis=0),np.repeat(np.log1p(p['arc']),2))).astype('f')

    def __call__(self,edges):
        a,b = edges.T
        i,j = a//2,b//2
        delta = self.xy[b]-self.xy[a]
        dx,dy = np.abs(delta).T
        d = norm(delta)
        u,v = self.tangent[a],self.tangent[b]
        proj1,proj2 = (u*delta).sum(1),-(v*delta).sum(1)
        e1 = norm(delta-np.maximum(proj1,0)[:,None]*u)
        e2 = norm(delta+np.maximum(proj2,0)[:,None]*v)
        c1,c2 = proj1/np.maximum(d,1),proj2/np.maximum(d,1)
        same = self.tracks[a]==self.tracks[b]
        both = a%2+b%2
        forward = ((a%2)-(b%2))*delta[:,1]
        rank = self.index[j]-self.index[i]
        sep = np.abs(rank)
        span = self.p['span'][:,1]
        overlap = np.minimum(self.high[i],self.high[j])-np.maximum(self.low[i],self.low[j])
        out = [dx/720,dy/800,d/800,np.log1p(dx),np.log1p(dy),np.log1p(d),
               both==0,both==1,both==2,np.sign(forward),np.minimum(0,forward),
               np.log1p(np.minimum(e1,e2)),np.log1p(np.maximum(e1,e2)),np.log1p((e1+e2)/2),
               np.minimum(c1,c2),np.maximum(c1,c2),-cosine(u,v),
               np.abs(self.curve[a]-self.curve[b]),np.abs(self.curve[a]+self.curve[b]),
               np.maximum(0,overlap),np.maximum(0,overlap)/(1+np.minimum(span[i],span[j])),
               same,same*np.abs(self.rel[a]-self.rel[b]),same*np.log1p(sep),
               same*(rank*((a%2)-(b%2))==1),np.minimum(self.crowd[i],self.crowd[j]),np.maximum(self.crowd[i],self.crowd[j])]
        for ends,whole,std in self.colors:
            for diff in (ends[a]-ends[b],whole[i]-whole[j]):
                out.extend((np.abs(diff).sum(1),norm(diff)))
            out.extend((norm(std[a]-std[b]),norm(std[a]+std[b])))
        local = self.windows[a]==self.windows[b]
        lo,hi = self.emb[a],self.emb[b]
        tested = (d<=25)&(dy<=20)
        valley = np.zeros(len(a),bool)
        if self.valleys.size:
            codes = key(a[tested],b[tested],self.n)
            idx = np.searchsorted(self.valleys,codes).clip(max=len(self.valleys)-1)
            valley[tested] = self.valleys[idx]==codes
        left,right = self.support[a],self.support[b]
        out.extend((np.abs(self.hsv[a]-self.hsv[b]),local,local*norm(lo-hi),local*cosine(lo,hi),
                    tested,valley,tested&~valley,np.minimum(left,right),np.maximum(left,right),np.abs(left-right)))
        result = np.column_stack(out).astype('f',copy=False)
        assert np.isfinite(result).all()
        return result


def graph(p):
    return candidates(p,k=CONFIG['k'])
