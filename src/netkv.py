"""NetKV single-request decision, §III–IV, eq. 2–7 and Algorithm 1.

Only the external cost inputs are modeled here. The actual network time is
measured by the packet simulator. The in-flight map is scoped to one source.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from .lab import Offer


@dataclass(frozen=True)
class Tier:
    gbps:float
    external:float=0.
    latency_ns:int=0
    label:int=0


@dataclass(frozen=True)
class Decoder:
    dst:int
    tier:Tier
    free_bytes:int
    cache:set[int]=field(default_factory=set)
    batch:int=0
    queued:int=0


@dataclass(frozen=True)
class DecodeModel:
    max_batch:int
    intercept_ns:int
    slope_ns:int
    reserve_bytes:int=0

    def compute_ns(self,d):
        if not 0<=d.batch<=self.max_batch or d.queued<0:
            raise ValueError('invalid decoder state')
        blocked=max(0,d.queued-(self.max_batch-d.batch))
        iteration=self.intercept_ns+self.slope_ns*d.batch
        return blocked*iteration+iteration+self.slope_ns


def transfer_ns(size,tier,active,cap=16):
    if (size<0 or active<0 or tier.gbps<=0 or not 0<=tier.external<1 or tier.latency_ns<0):
        raise ValueError('invalid tier')
    if cap is not None:
        if cap<1:raise ValueError('invalid counter cap')
        active=min(cap,active)
    return 8*size*(1+active)/(tier.gbps*(1-tier.external))+tier.latency_ns


def cache_hit(hashes,cache,tokens,block=16):
    if block<=0 or tokens<0:
        raise ValueError('bad block size or length')
    hits=0
    for h in hashes:
        if h not in cache or hits+block>tokens: break
        hits+=block
    return hits


def offers(decoders,tokens,bytes_per_token,hashes,model,block=16):
    if tokens<=0 or bytes_per_token<=0:
        raise ValueError('bad payload')
    options=[]
    for d in decoders:
        miss=tokens-cache_hit(hashes,d.cache,tokens,block)
        size=miss*bytes_per_token
        if d.free_bytes>=size+model.reserve_bytes:
            options.append(Offer(d.dst,size,model.compute_ns(d)))
    return options


def select(decoders,tokens,bytes_per_token,hashes,model,active,block=16,cap=16):
    tiers={d.dst:d.tier for d in decoders}
    options=offers(decoders,tokens,bytes_per_token,hashes,model,block)
    def cost(x):
        t=tiers[x.dst]
        return transfer_ns(x.size,t,active.get(t,0),cap=cap)+x.penalty_ns
    return min(options,key=cost,default=None)
