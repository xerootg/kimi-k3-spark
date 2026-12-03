# Local GGUF header reader: prints tensors (name, dims, type, shard, absolute offset) as JSON lines.
import sys, struct, json, os
def read(path):
    f=open(path,'rb')
    def u(fmt): n=struct.calcsize(fmt); return struct.unpack('<'+fmt,f.read(n))[0]
    def s(): n=u('Q'); return f.read(n).decode('utf-8','replace')
    assert f.read(4)==b'GGUF'; ver=u('I'); nt=u('Q'); nkv=u('Q')
    SC={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    def val(t):
        if t==8: return s()
        if t==9:
            et=u('I'); n=u('Q')
            if et in SC: f.read(n*struct.calcsize(SC[et])); return None
            for _ in range(n): val(et)
            return None
        return u(SC[t])
    kv={}
    for _ in range(nkv):
        k=s(); t=u('I'); kv[k]=val(t)
    al=kv.get('general.alignment',32); ts=[]
    for _ in range(nt):
        name=s(); nd=u('I'); dims=[u('Q') for _ in range(nd)]; typ=u('I'); off=u('Q'); ts.append((name,dims,typ,off))
    do=(f.tell()+al-1)//al*al
    return ts,do
for p in sys.argv[1:]:
    ts,do=read(p)
    for name,dims,typ,off in ts:
        print(json.dumps(dict(name=name,dims=dims,type=typ,file=os.path.basename(p),abs=do+off)))
