"""Print a GGUF file's metadata keys and tensor list from its header bytes."""
import struct, sys
def rd(f, fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))
def rs(f): (n,)=rd(f,'Q'); return f.read(n).decode('utf-8','replace')
SZ={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(f,t):
    if t==8: return rs(f)
    if t==9:
        (at,n)=rd(f,'IQ')
        items=[val(f,at) for _ in range(n)]
        return f"[{n} x type{at}]" + (str(items[:6]) if at!=8 else '')
    return rd(f,SZ[t])[0]
f=open(sys.argv[1],'rb'); magic=f.read(4); (ver,nt,nkv)=rd(f,'IQQ')
print('version',ver,'tensors',nt,'kv',nkv)
for _ in range(nkv):
    k=rs(f); (t,)=rd(f,'I'); v=val(f,t)
    if 'tokenizer.ggml.' in k and k.split('.')[-1] in ('tokens','token_type','merges'): v=str(v)[:20]
    print('KV',k,'=',v)
names=[]
for _ in range(nt):
    n=rs(f); (nd,)=rd(f,'I'); dims=rd(f,'Q'*nd); (tt,)=rd(f,'I'); rd(f,'Q'); names.append((n,dims,tt))
for n,d,t in names: print('T',n,d,t)
