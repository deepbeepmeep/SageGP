# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Newton-Schulz inverse and error feedback adapted from SageGP fast.py (Apache-2.0).
"""Triton preparation for the Sage3 GP kernels. All calibrations stay on the current GPU stream."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ns_inverse(a, eye, ITER: tl.constexpr):
    """Newton-Schulz inverse of an SPD tile, FP16 products with FP32 accumulation, fixed iteration count."""
    x = eye / tl.sum(tl.sum(tl.where(eye > 0, a, 0.), 1), 0)
    for _ in range(ITER):
        x = tl.dot(x.to(tl.float16), (2. * eye - tl.dot(a.to(tl.float16), x.to(tl.float16))).to(tl.float16))
    return x


@triton.jit
def _fast_spread(M, OUT, DAMP: tl.constexpr, STEPS: tl.constexpr, LOCAL: tl.constexpr):
    # Rows of block b: the correction of the later channels per unit of block b's rounding error, -(H_ll^-1 H_lb)^T, from the
    # precision of the channels not yet rounded (P_bb^-1 P_bl), downdated block by block.
    head = tl.program_id(0)
    i = tl.arange(0, 128)
    j = tl.arange(0, 16)
    eye = (i[:, None] == i[None, :]).to(tl.float32)
    eye16 = (j[:, None] == j[None, :]).to(tl.float32)
    m = tl.load(M + head * 16384 + i[:, None] * 128 + i[None, :])
    mean_diag = tl.maximum(tl.sum(tl.sum(m * eye, 1), 0) / 128., 1e-30)
    p = _ns_inverse(m / mean_diag + DAMP * eye, eye, STEPS)
    blocks = i // 16
    for b in tl.static_range(7):
        rows = tl.sum(tl.where((tl.arange(0, 8) == b)[:, None, None], tl.reshape(p, (8, 16, 128)), 0.), 0)
        pbb = tl.sum(tl.where((blocks == b)[None, None, :] & (j[None, :, None] == (i % 16)[None, None, :]), rows[:, None, :], 0.), 2)
        pbl = tl.where((blocks > b)[None, :], rows, 0.)
        s = tl.dot(_ns_inverse((pbb + tl.trans(pbb)) * 0.5, eye16, LOCAL).to(tl.float16), pbl.to(tl.float16))
        # Directly emit the FP16 B fragments of m16n8k16 in warp lane order.
        # Each lane takes a row pair in both row halves and both column halves.
        lane = (i[None, :] % 8) * 4 + (j[:, None] % 8) // 2
        elem = ((i[None, :] % 16) // 8) * 4 + (j[:, None] // 8) * 2 + j[:, None] % 2
        offset = (head * 64 + b * 8 + blocks[None, :]) * 256 + lane * 8 + elem
        tl.store(OUT + offset, s.to(tl.float16), mask=blocks[None, :] > b)
        p -= tl.dot(tl.trans(pbl).to(tl.float16), s.to(tl.float16))


@triton.jit
def _gather(Q,K,OUT,P,N,H:tl.constexpr,S:tl.constexpr,PRE:tl.constexpr,QP:tl.constexpr,
            LIVE=None, PREFIX=None, KP=None, DYNAMIC_PREFIX:tl.constexpr=False):
    if DYNAMIC_PREFIX:
        P=tl.maximum(1,P+tl.minimum(N,tl.load(LIVE))-N)
    if LIVE is not None:
        N=tl.maximum(P+1,tl.minimum(N,tl.load(LIVE)))
    idx=tl.program_id(0)*32+tl.arange(0,32)
    head=tl.program_id(1)
    # Integer nearest-neighbour with endpoints included in each segment.
    if PRE==0:
        tok=(idx*(N-1)+(S-1)//2)//(S-1)
    else:
        i=(idx*(P-1)+(PRE-1)//2)//(PRE-1)
        j=P+((idx-PRE)*(N-P-1)+(S-PRE-1)//2)//(S-PRE-1)
        tok=tl.where(idx<PRE,i,j)
    offset=(tok[:,None]*H+head)*128+tl.arange(0,128)[None,:]
    dst=(head*S+idx[:,None])*128+tl.arange(0,128)[None,:]
    if KP is not None:
        d=tl.arange(0,128)[None,:]
        kp=tl.load(KP+offset,tok[:,None]<P,other=0.)
        kb=tl.load(K+((tok[:,None]-P)*H+head)*128+d,tok[:,None]>=P,other=0.)
        k=tl.where(tok[:,None]<P,kp,kb)
    else:
        k=tl.load(K+offset)
    if QP!=PRE:
        qi=(idx*(P-1)+(QP-1)//2)//(QP-1)
        qj=P+((idx-QP)*(N-P-1)+(S-QP-1)//2)//(S-QP-1)
        row=tl.where(idx<QP,qi,qj)
        if PREFIX is not None:
            # Rectangular body queries retain the original prefix statistics.
            d=tl.arange(0,128)[None,:]
            qp=tl.load(PREFIX+(row[:,None]*H+head)*128+d,row[:,None]<P,other=0.)
            qb=tl.load(Q+((row[:,None]-P)*H+head)*128+d,row[:,None]>=P,other=0.)
            q=tl.where(row[:,None]<P,qp,qb)
        else:
            q=tl.load(Q+(row[:,None]*H+head)*128+tl.arange(0,128)[None,:])
    else:
        q=tl.load(Q+offset)
    tl.store(OUT+dst,k)
    tl.store(OUT+H*S*128+dst,q)


@triton.jit
def _balance(MEAN,M,SIGN,A,B,OUT,H:tl.constexpr,S:tl.constexpr,POWER:tl.constexpr):
    h=tl.program_id(1)
    tile=tl.program_id(0)
    d=tl.arange(0,128)
    i=tile*16+tl.arange(0,16)
    u=tl.load(MEAN+h*128+d)
    v=tl.load(MEAN+h*128+i)
    signs=tl.load(SIGN+d)
    kd=tl.load(M+h*16384+129*d)/S-u*u
    qd=tl.load(M+(h+H)*16384+129*d)/S
    ki=tl.load(M+h*16384+129*i)/S-v*v
    qi=tl.load(M+(h+H)*16384+129*i)/S
    r=tl.maximum(kd,1.e-10)/tl.maximum(qd,1.e-10)
    r2=tl.maximum(ki,1.e-10)/tl.maximum(qi,1.e-10)
    if POWER==1.:
        g=tl.sqrt(tl.sqrt(r))
        g2=tl.sqrt(tl.sqrt(r2))
    else:
        g=tl.exp2(tl.log2(r)*(.25*POWER))
        g2=tl.exp2(tl.log2(r2)*(.25*POWER))
    g=tl.maximum(.125,tl.minimum(8.,g))
    g2=tl.maximum(.125,tl.minimum(8.,g2))
    if tile==0:
        tl.store(A+h*128+d,signs*g)
        tl.store(B+h*128+d,signs/g)
    scale=g2[:,None]*g[None,:]
    off=h*16384+i[:,None]*128+d[None,:]
    a=tl.load(M+off)/S-v[:,None]*u[None,:]
    b=tl.load(M+H*16384+off)/S
    tl.store(OUT+off,a/scale)
    tl.store(OUT+H*16384+off,b*scale)


@triton.jit
def _gram(X,Y,U,H:tl.constexpr,S:tl.constexpr):
    head=tl.program_id(1)
    tile=tl.program_id(0)
    i=(tile//2)*64+tl.arange(0,64)
    j=(tile%2)*64+tl.arange(0,64)
    accum=tl.full((64,64),0.,tl.float32)
    sums=tl.full((64,),0.,tl.float32)
    for r in range(S//32):
        offs=(head*S+r*32+tl.arange(0,32))*128
        x=tl.load(X+offs[:,None]+i[None,:])
        y=tl.load(X+offs[:,None]+j[None,:])
        accum=tl.dot(tl.trans(x),y,accum)
        sums+=tl.sum(x.to(tl.float32),axis=0)
    tl.store(Y+head*16384+i[:,None]*128+j[None,:],accum)
    if (head<H) & (tile%2==0):
        tl.store(U+head*128+i,sums/S)


def moments(q,k,p,buf,signs,rot,pre=160,count=1024,power=1.,damp=.02,it=14,local=10,gram=False,qp=None,workspace=None,
            live=None,prefix_query=None,prefix_key=None,dynamic_prefix=False):
    n,h=k.shape[1:3]
    if prefix_key is not None:
        n+=p
    assert 0<=p<n and 1<pre<count-1 and count%32==0
    if p==0:pre=0
    size=2*h*count*128
    assert buf.numel()>=size*2
    rows=buf.view(-1)[:2*size].view(torch.bfloat16).view(2*h,count,128)
    _gather[(count//32,h)](q,k,rows,p,n,h,count,pre,pre if qp is None else qp,live,prefix_query,prefix_key,dynamic_prefix,num_warps=4)
    if gram:
        if workspace is None:
            raw=torch.empty((2*h,128,128),device=q.device,dtype=torch.float32)
        else:
            # The key packer consumes the result before overwriting the workspace.
            raw,both,tmp=workspace.view(torch.float32).view(-1)[:6*h*128*128].view(3,2*h,128,128).unbind()
        mean=torch.empty((h,128),device=q.device,dtype=torch.float32)
        _gram[(4,2*h)](rows,raw,mean,h,count,num_warps=4,num_stages=3)
    else:
        raw=torch.bmm(rows.mT,rows,out_dtype=torch.float32)
        mean=rows[:h].mean(1,dtype=torch.float32)
    qs,ks=torch.empty_like(mean),torch.empty_like(mean)
    if workspace is None:both=torch.empty_like(raw)
    else:assert gram
    _balance[(8,h)](mean,raw,signs,qs,ks,both,h,count,power,num_warps=4)
    if workspace is None:
        metric=(rot.mT @ both @ rot).contiguous()
    else:
        torch.matmul(rot.mT,both,out=tmp)
        metric=torch.matmul(tmp,rot,out=raw)
        torch.autograd.graph.increment_version(workspace)
    # V packing starts after both Q/K launches, so these rows are free.
    out=buf.view(torch.float16).view(-1)[:2*h*16384].view(2*h,128,128)
    _fast_spread[(2*h,)](metric,out,damp,it,local,num_warps=8)
    sq,sk=out.chunk(2)
    torch.autograd.graph.increment_version(buf)
    return sq,sk,mean,qs,ks


@triton.jit
def _center(V,Y,P,N,H:tl.constexpr,LENGTH:tl.constexpr,FRACTION:tl.constexpr,LIVE=None,REPEAT=None,
            DYNAMIC_PREFIX:tl.constexpr=False, CTA_ROWS:tl.constexpr=0):
    if DYNAMIC_PREFIX:
        P=tl.maximum(1,P+tl.minimum(N,tl.load(LIVE))-N)
    if LIVE is not None:
        N=tl.maximum(P+1,tl.minimum(N,tl.load(LIVE)))
    h=tl.program_id(0)
    d=tl.program_id(1)*16+tl.arange(0,16)
    j=tl.arange(0,LENGTH)
    row=P+((N-P-1)*j+(LENGTH-1)//2)//(LENGTH-1)
    if REPEAT is not None:
        row=tl.minimum(row,tl.load(REPEAT))
    if LIVE is not None:
        x=tl.load(V+(row[:,None]*H+h)*128+d[None,:],tl.load(LIVE)>P,other=0.).to(tl.float32)
    else:
        x=tl.load(V+(row[:,None]*H+h)*128+d[None,:]).to(tl.float32)
    y=tl.sum(x,axis=0)*(FRACTION/LENGTH)
    if CTA_ROWS:
        # Seed the per-CTA scratch in its own output rows, in the same pass.
        for r in range(0,N,CTA_ROWS):
            tl.store(Y+(r*H+h)*128+d,y)
    else:
        tl.store(Y+h*128+d,y)


@triton.jit
def _local(Q,K,V,Y,H:tl.constexpr,B:tl.constexpr,C:tl.constexpr):
    head=tl.program_id(1)
    d=tl.arange(0,128)
    rows=tl.program_id(0)*B+tl.arange(0,B)
    idx=(rows[:,None]*H+head)*128+d[None,:]
    q=tl.load(Q+idx)
    m=tl.full([B],-float('inf'),tl.float32)
    l=tl.full([B],0.,tl.float32)
    z=tl.full([B,128],0.,tl.float32)
    for j in range(512//C):
        offs=((j*C+tl.arange(0,C))[:,None]*H+head)*128+d[None,:]
        k=tl.load(K+offs)
        a=tl.dot(q,tl.trans(k))
        u=tl.maximum(m,tl.max(a,axis=1)*0.12751743082459868)
        w=tl.exp2(a*0.12751743082459868-u[:,None])
        b=tl.exp2(m-u)
        l=l*b+tl.sum(w,axis=1)
        v=tl.load(V+offs)
        z=tl.dot(w.to(tl.bfloat16),v,z*b[:,None])
        m=u
    tl.store(Y+idx,z/l[:,None])


def local(q,k,v,out,tiles,shape):
    b,c,w,s=shape
    assert 192*tiles%b==0 and 1<=tiles<=3
    h=q.size(2)
    _local[(192*tiles//b,h)](q,k,v,out,h,b,c,num_warps=w,num_stages=s)
    torch.autograd.graph.increment_version(out)


@triton.jit
def _grouped(Q,K,Y,N,H:tl.constexpr,PITCH,LO:tl.constexpr,HI:tl.constexpr,
             S:tl.constexpr,C:tl.constexpr,POWER:tl.constexpr,R:tl.constexpr,CTA_ROWS:tl.constexpr=0):
    head=tl.program_id(0)
    row=tl.arange(0,128)*(N//128)
    col=tl.arange(0,128)
    # Eight complete groups, spread over the length, in the same 512-row
    # transpose as the fused K/V packers. Each group uses a different column.
    group=col//16
    key=group*((N//4096)*512+3)+(col%16)*32
    d=tl.arange(0,128)
    q=tl.load(Q+(row[:,None]*H+head)*128+d[None,:])
    k=tl.load(K+(key[:,None]*H+head)*128+d[None,:])
    z=tl.reshape(tl.dot(q,tl.trans(k))*0.08838834764831845,(1024,16))
    z=z-tl.sum(z,axis=1)[:,None]*(1./16)
    sigma=tl.sum(tl.sqrt(tl.sum(z*z,axis=1)*(1./15)),axis=0)*(1./1024)
    f=tl.maximum(0.,tl.minimum(1.,(HI-sigma)/(HI-LO)))
    sharp=tl.maximum(0.,tl.minimum(1.,(sigma-1.6)*1.25))
    g=f if POWER==1 else f*f
    addr=Y+(head+1)*PITCH-4
    slope=S+(2.-S)*f+R*sharp
    center=C+(7.2-C)*g+1.5*R*sharp
    if CTA_ROWS:
        for i in range(0,tl.cdiv(N,CTA_ROWS),64):
            r=i+tl.arange(0,64)
            dst=addr+r*CTA_ROWS*H*PITCH
            mask=r*CTA_ROWS+1<N
            tl.store(dst,1.,mask)
            tl.store(dst+1,slope,mask)
            tl.store(dst+2,center,mask)
            tl.store(dst+3,sigma,mask)
    else:
        tl.store(addr,1.)
        tl.store(addr+1,slope)
        tl.store(addr+2,center)
        tl.store(addr+3,sigma)


@triton.jit
def _spread(z):
    x=tl.reshape(z,(1024,16))
    x=x-tl.sum(x,axis=1)[:,None]*(1./16)
    return tl.sum(tl.sqrt(tl.sum(x*x,axis=1)*(1./15)),axis=0)*(1./1024)


@triton.jit
def _layout(Q,K,Y,N,H:tl.constexpr,PITCH,TH:tl.constexpr,NEAR:tl.constexpr,FAR:tl.constexpr,
            LO:tl.constexpr,HI:tl.constexpr,S:tl.constexpr,C:tl.constexpr,R:tl.constexpr):
    head=tl.program_id(0)
    row=tl.arange(0,128)*(N//128)
    col=tl.arange(0,128)
    d=tl.arange(0,128)
    q=tl.load(Q+(row[:,None]*H+head)*128+d[None,:])
    g=col//16
    stripe=g*((N//4096)*512+3)+(col%16)*32
    k=tl.load(K+(stripe[:,None]*H+head)*128+d[None,:])
    base=_spread(tl.dot(q,tl.trans(k))*.08838834764831845)
    # Same bijection as the CUDA packers. This is a per-head choice.
    blocks=N//16
    i=g*(blocks//8)
    j=col%16
    a=i+((j*(-FAR))&15)*(blocks//16)
    distant=j*blocks+tl.where(a>=blocks,a-blocks,a)
    near=(i//2)*32+j*2+(i&1) if NEAR==2 else i*16+j
    mode=tl.where(base>=TH,FAR,NEAR)
    key=tl.where(base>=TH,distant,near)
    v=tl.load(K+(key[:,None]*H+head)*128+d[None,:])
    sigma=_spread(tl.dot(q,tl.trans(v))*.08838834764831845)
    f=tl.maximum(0.,tl.minimum(1.,(HI-sigma)/(HI-LO)))
    sharp=tl.maximum(0.,tl.minimum(1.,(sigma-1.6)*1.25))
    addr=Y+(head+1)*PITCH-4
    tl.store(addr,1.)
    tl.store(addr+1,S+(2.-S)*f+R*sharp)
    tl.store(addr+2,C+(7.2-C)*f+1.5*R*sharp)
    tl.store(addr+3,mode.to(tl.float32))


@triton.jit
def _wide(Q,K,Y,N,H:tl.constexpr,PITCH,LO:tl.constexpr,HI:tl.constexpr,
          S:tl.constexpr,C:tl.constexpr,RATIO:tl.constexpr):
    head=tl.program_id(0)
    row=tl.arange(0,128)*(N//128)
    col=tl.arange(0,128)
    # First 64 keys already have BF16 values and exponential weights.
    key=64+((col//16)*((N-64)//128)*16)+(col%16)
    d=tl.arange(0,256)
    q=tl.load(Q+(row[:,None]*H+head)*256+d[None,:])
    k=tl.load(K+(key[:,None]*H+head)*256+d[None,:])
    sigma=_spread(tl.dot(q,tl.trans(k))*.0625)
    f=tl.maximum(0.,tl.minimum(1.,(HI-sigma)/(HI-LO)))
    addr=Y+(2*head+1)*PITCH-4
    tl.store(addr,RATIO)
    tl.store(addr+1,S+(2.-S)*f)
    tl.store(addr+2,C+(7.2-C)*f)
    tl.store(addr+3,sigma)


@triton.jit
def _repeated(Q, K, V, Live, Out, rows, keys, heads, ratio, pitch,
              M: tl.constexpr, N: tl.constexpr):
    # All identical rows contribute one log multiplicity. Accumulate in
    # FP32, including the repeated row. The length stays on the device.
    h = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.arange(0, N)
    d = tl.arange(0, 128)
    qo = (i[:, None] * heads + h)*128 + d[None, :]
    q = tl.load(Q + qo, i[:, None] < rows, 0)
    live = tl.minimum(keys, tl.maximum(0, tl.load(Live)))
    end = tl.minimum(live + 1, keys)
    mult = tl.log2(tl.maximum(1, keys - live).to(tl.float32))
    mx = tl.full([M], -float("inf"), tl.float32)
    den = tl.full([M], 0., tl.float32)
    acc = tl.full([M, 128], 0., tl.float32)
    for start in range(0, end, N):
        cols = j + start
        off = cols[:, None] * pitch + (h // ratio)*128 + d[None, :]
        k = tl.load(K + off, cols[:, None] < end, 0)
        v = tl.load(V + off, cols[:, None] < end, 0)
        z = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        z += tl.where(cols == live, mult, 0.)[None, :]
        z = tl.where(cols[None, :] < end, z, -float('inf'))
        hi = tl.maximum(mx, tl.max(z, 1))
        alpha = tl.exp2(mx - hi)
        prob = tl.exp2(z - hi[:, None])
        den = den * alpha + tl.sum(prob, 1)
        acc = tl.dot(prob.to(tl.bfloat16), v, acc * alpha[:, None])
        mx = hi
    tl.store(Out + qo, acc / den[:, None], i[:, None] < rows)
