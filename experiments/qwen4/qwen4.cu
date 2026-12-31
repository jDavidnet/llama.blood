// Experimental single-stream Qwen4-35B-A3B CUDA operations for llama.blood.
// The model arithmetic follows llama.cpp's qwen4exp graph (MIT). See THIRD_PARTY.md.
// Weight offsets generated from the pinned GGUF. src/qwen4.blood drives the operations and src/chonk.blood picks the expert slots.
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime.h>
#include "../../src/kernels/cuda/common.cuh"
#include <map>
#include <string>
#include <stdexcept>
#include <algorithm>
using U=unsigned;
using B=uint8_t;
using std::string;
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> T *alloc(size_t n){T *p;ck(cudaMalloc(&p,n*sizeof(T)));return p;}
static B* map_shard(string path,int i,size_t size){
    string suffix="-00001-of-00003.gguf";
    if(path.size()<suffix.size()||path.substr(path.size()-suffix.size())!=suffix)throw std::runtime_error("expected first Qwen4 Q4_K_M shard");
    path[path.size()-suffix.size()+5]='0'+i;
    HANDLE fd=CreateFileA(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    LARGE_INTEGER len;
    if(fd==INVALID_HANDLE_VALUE||!GetFileSizeEx(fd,&len)||len.QuadPart!=size)throw std::runtime_error("wrong Qwen4 GGUF shard "+path);
    HANDLE m=CreateFileMappingA(fd,nullptr,PAGE_READONLY,0,0,nullptr);
    CloseHandle(fd);
    B *p=(B*)MapViewOfFile(m,FILE_MAP_READ,0,0,0);CloseHandle(m);
    if(!p)throw std::runtime_error("cannot map "+path);
    return p;
}
struct Weight{B *p;int type,n,m;};
static std::map<string,Weight> weights;
static void add(string name,B* p,size_t bytes,int type,int n,int m){
    if(name.find("_exps.")==string::npos && name!="per_layer_token_embd.weight"){
        B *gpu=alloc<B>(bytes);ck(cudaMemcpy(gpu,p,bytes,cudaMemcpyHostToDevice));p=gpu;
    }
    weights[name]={p,type,n,m};
}
#include "layout.h"
static string prefix;
static Weight w(string s){return weights.at(prefix+s+".weight");}
static float *f(string s){return (float*)w(s).p;}
constexpr int D=2048, E=589824, N=2048;
static float *res,*xn,*lo,*gates,*x,*a,*b,*c,*d,*out,*hist,*state,*kv,*phist,*logits,*scores,*coeff;
static B *loaded,*ple;
static U *idx,slots,prev1,prev2;
__device__ float sig(float v){return 1.f/(1.f+expf(-v));}
__device__ float sil(float v){return v*sig(v);}
__device__ float sum256(float v){
    __shared__ float part[8];
    int i=threadIdx.x;
    v=warp_sum(v);
    __syncthreads();
    if(i%32==0)part[i/32]=v;
    __syncthreads();
    return warp_sum((i%32)<8?part[i%32]:0.f);
}
struct Float32{
    static __device__ void decode8(const B* row,U k,U part,float *o){
        for(int j=0;j<8;j++)o[j]=((const float*)row)[k+8*part+j];
    }
};
struct Banks{B *p[8];};
template<class T,int bytes,bool expert=false>
__global__ void gemv(const B *p,const float *src,float *dst,int n,int m,Banks banks){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32,h=blockIdx.y;
    if(r>=m)return;
    const B *row=(expert?banks.p[h]:p)+(size_t)r*n/256*bytes;
    if(expert && n==512)src+=h*n;
    float s=0;
    for(int k=lane*8;k<n;k+=256){
        float v[8];T::decode8(row,k&~31,(k/8)%4,v);
        #pragma unroll
        for(int j=0;j<8;j++)s+=src[k+j]*v[j];
    }
    s=warp_sum(s);
    if(!lane)dst[h*m+r]=s;
}
static void mm(Weight t,float* src,float* dst){
    dim3 grid((t.m+3)/4);
    if(t.type==8)gemv<Q8_0,272><<<grid,128>>>(t.p,src,dst,t.n,t.m,{});
    else if(t.type==30)gemv<BF16,512><<<grid,128>>>(t.p,src,dst,t.n,t.m,{});
    else if(t.type==0)gemv<Float32,1024><<<grid,128>>>(t.p,src,dst,t.n,t.m,{});
    else throw std::runtime_error("unknown matrix type");
}
__global__ void embed(B* p,float* dst){
    int i=blockIdx.x*256+threadIdx.x;
    const B* q=p+34*((i%D)/32);
    dst[i]=load_half(q)*((const signed char*)q)[2+i%32];
}
__global__ void norm(const float *src,const float *gamma,float* dst,int size,bool l2=false,const float *gate=nullptr){
    int off=blockIdx.x*size;
    float v=0;
    for(int i=threadIdx.x;i<size;i+=256){float t=src[off+i];v+=t*t;}
    float scale=rsqrtf((sum256(v)/(l2?1.f:float(size)))+1e-6f);
    for(int i=threadIdx.x;i<size;i+=256)dst[off+i]=src[off+i]*scale*(gamma?gamma[(size==D?off:0)+i]:1.f)*(gate?sig(gate[off+i]):1.f);
}
__global__ void hc_low(float *p,bool inject){
    int i=threadIdx.x;p[i]=sil(p[i]*0.25f);
    if(inject&&i<4)p[256+i]=2*sig(p[256+i]*.25f);
}
__global__ void mix(float *z,float *g,float *y){
    int i=blockIdx.x*256+threadIdx.x;
    float s=0;for(int j=i;j<8192;j+=D)s+=z[j]*sig(g[j]);
    y[i]=s*.25f;
}
__global__ void combine(float *r,float *o,float *inj){
    int i=blockIdx.x*256+threadIdx.x;
    r[i]+=o[i%D]*inj[i/D];
}
static void hc(string name,bool inject=true){
    norm<<<4,256>>>(res,f(name+"_norm"),xn,D);
    mm(w(name+(inject?"_down_inject":"_down")),xn,lo);
    hc_low<<<1,256>>>(lo,inject);
    mm(w(name+"_up"),lo,gates);
    mix<<<8,256>>>(xn,gates,x);
}
__global__ void conv(float *v,float *history,float *filter){
    int i=blockIdx.x*256+threadIdx.x;
    float s=v[i]*filter[4*i+3];
    for(int j=0;j<3;j++){
        s+=history[i+8192*j]*filter[4*i+j];
        history[i+8192*j]=(j==2?v[i]:history[i+8192*(j+1)]);
    }
    v[i]=sil(s);
}
// One warp per value channel updates one row of the recurrent matrix.
__global__ void delta(float *v,float *ba,float *dt,float *alpha,float *st,float *y){
    int r=blockIdx.x*4+threadIdx.x/32,h=r/128,lane=threadIdx.x%32;
    float decay=expf(alpha[h]*log1pf(expf(fminf(ba[32+h]+dt[h],80.f))));
    float beta=sig(ba[h]);
    float *q=v+(h%16)*128,*k=q+2048,*s=st+128*r;
    float mem[4],proj=0;
    for(int i=0;i<4;i++){int j=lane+i*32;mem[i]=s[j]*decay;proj+=mem[i]*k[j];}
    float diff=(v[4096+r]-warp_sum(proj))*beta,t=0;
    for(int i=0;i<4;i++){int j=lane+i*32;s[j]=mem[i]+diff*k[j];t+=s[j]*q[j];}
    t=warp_sum(t);
    if(!lane)y[r]=t*0.08838834764831844f;
}
static void recurrent(int l){
    mm(w("attn_qkv_gate"),x,a);mm(w("ssm_beta_alpha"),x,b);
    conv<<<32,256>>>(a,hist+l*8192*3,f("ssm_conv1d"));
    norm<<<32,256>>>(a,nullptr,a,128,true);
    delta<<<1024,128>>>(a,b,(float*)weights.at(prefix+"ssm_dt.bias").p,(float*)weights.at(prefix+"ssm_a").p,state+l*4096*128,c);
    norm<<<32,256>>>(c,f("ssm_norm"),c,128,false,a+8192);
    mm(w("ssm_out"),c,out);
}
// With <= 2048 tokens all visible blocks fit in the indexer's top-k.
__global__ void rope(float *p,float *scale,float *dst,int stride,int pos){
    int i=threadIdx.x;
    p+=stride*blockIdx.x;dst+=256*blockIdx.x;
    float z=p[i],inv=rsqrtf(sum256(z*z)/256+1e-6f);
    float u=z*inv*scale[i];
    if(i<64){
        float v=p[i^32]*inv*scale[i^32];
        float theta=pos*powf(1.e7f,-float(i%32)/32);
        u=u*cosf(theta)+(i<32?-v:v)*sinf(theta);
    }
    dst[i]=u;
}
__global__ void att(float *q,float *raw,float *keys,float *values,float *y,int pos){
    __shared__ float s[N];
    int h=blockIdx.x,i=threadIdx.x;
    q+=256*h; keys+=256*(h/8);values+=256*(h/8);
    for(int t=i/32;t<=pos;t+=8){
        float acc=0;for(int j=i%32;j<256;j+=32)acc+=q[j]*keys[t*512+j];
        acc=warp_sum(acc);if(i%32==0)s[t]=acc*.0625f;
    }
    __syncthreads();
    float mx=-FLT_MAX;
    for(int j=i%32;j<=pos;j+=32)mx=fmaxf(mx,s[j]);
    mx=warp_max(mx);
    __syncthreads();
    float denom=0;
    for(int j=i;j<=pos;j+=256){float v=expf(s[j]-mx);s[j]=v;denom+=v;}
    denom=sum256(denom);
    float v=0;for(int j=0;j<=pos;j++)v+=values[j*512+i]*s[j];
    y[h*256+i]=v/denom*sig(raw[512*h+256+i]);
}
static void attention(int l,int pos){
    float *k=kv+(l/4)*N*1024,*v=k+N*512;
    mm(w("attn_q"),x,a);mm(w("attn_k"),x,b);mm(w("attn_v"),x,v+pos*512);
    rope<<<16,256>>>(a,f("attn_q_norm"),c,512,pos);
    rope<<<2,256>>>(b,f("attn_k_norm"),k+pos*512,256,pos);
    att<<<16,256>>>(c,a,k,v,d,pos);mm(w("attn_output"),d,out);
}
__global__ void iq4(const B *p,float *v){
    const int vals[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    int i=blockIdx.x*256+threadIdx.x;
    auto q=p+18*(i/32);
    v[i]=load_half(q)*vals[(q[2+i%16]>>(i%32>=16?4:0))&15];
}
__global__ void ple_gate(float *key,float *query,float *value,float *y){
    int base=blockIdx.x*D;float s=0;
    for(int i=threadIdx.x;i<D;i+=256)s+=key[base+i]*query[base+i];
    float z=sum256(s)*.0220970869f;
    float gate=sig(copysignf(sqrtf(fmaxf(fabsf(z),1e-6f)),z));
    for(int i=threadIdx.x;i<D;i+=256)y[base+i]=value[i]*gate;
}
__global__ void ple_history(float *r,float *v,float *n,float *h,const uint16_t *weights,int pos){
    int i=blockIdx.x*256+threadIdx.x;float t=0;
    for(int k=0;k<4;k++){
        float u=k==3?n[i]:h[((pos+3*k)%9)*8192+i];
        t+=u*__uint_as_float(U(weights[4*i+k])<<16);
    }
    h[(pos%9)*8192+i]=n[i];
    r[i]+=v[i]+sil(t);
}
static void ple_mix(int pos){
    iq4<<<8,256>>>(ple,x);
    mm(w("ple_key"),x,a);mm(w("ple_value"),x,b);
    norm<<<4,256>>>(a,f("ple_norm_key"),a,D);
    norm<<<4,256>>>(res,f("ple_norm_query"),c,D);
    ple_gate<<<4,256>>>(a,c,b,d);
    norm<<<4,256>>>(d,f("ple_norm_conv"),xn,D);
    ple_history<<<32,256>>>(res,d,xn,phist,(uint16_t*)w("ple_conv1d").p,pos);
}
static void start_token(U token,int pos){
    if(token>=248320||pos>=N)throw std::runtime_error("token or position out of range");
    prefix="";
    B rows[16*72],*table=w("per_layer_token_embd").p;
    uint64_t hash=token*layer_multipliers[0]^(prev1*layer_multipliers[1]);
    for(int h=0;h<16;h++){
        if(h==8)hash^=prev2*layer_multipliers[2];
        size_t id=hash%head_vocab_sizes[h]+head_offsets[h];
        memcpy(rows+h*72,table+id*72,72);
    }
    prev2=token==248044?248044:prev1;prev1=token;
    ck(cudaMemcpy(ple,rows,sizeof rows,cudaMemcpyHostToDevice));
    embed<<<32,256>>>(w("token_embd").p+token*2176ULL,res);
}
__global__ void top8(float *v,U *ids,float *p){
    if(threadIdx.x)return;
    float total=0,top=0;
    for(int k=0;k<8;k++){
        U j=0;for(U i=1;i<256;i++)if(v[i]>v[j])j=i;
        if(k==0)top=v[j];p[k]=expf(v[j]-top);total+=p[k];
        ids[k]=j;v[j]=-FLT_MAX;
    }
    for(int k=0;k<8;k++)p[k]/=total;
    p[8]=sig(v[256]);
}
static void route(int l,int pos,U *data){
    prefix="blk."+std::to_string(l)+".";
    if(l==1)ple_mix(pos);
    hc("hc_attn");
    if(l%4==3)attention(l,pos);else recurrent(l);
    combine<<<32,256>>>(res,out,lo+256);
    hc("hc_ffn");
    mm(w("ffn_gate_inp"),x,scores);
    mm(w("ffn_gate_inp_shexp"),x,scores+256);
    top8<<<1,1>>>(scores,idx,coeff);
    ck(cudaMemcpy(data,idx,8*sizeof(U),cudaMemcpyDeviceToHost));
}
__global__ void swig(float *g,float *v){
    int i=blockIdx.x*256+threadIdx.x;v[i]*=sil(g[i]);
}
__global__ void reduce_ffn(float *src,float *p,float *dst){
    int i=blockIdx.x*256+threadIdx.x;
    float z=0;for(int k=0;k<9;k++)z+=src[k*D+i]*p[k];dst[i]=z;
}
static void experts(U layer,U *data){
    Banks g,u,down;
    B *src[]={w("ffn_gate_exps").p,w("ffn_up_exps").p,w("ffn_down_exps").p};
    for(int j=0;j<8;j++){
        U expert=data[j],slot=data[j+8]&255;
        if(expert>=256||slot>=slots)throw std::runtime_error("bad expert slot");
        B* base=loaded+(layer*slots+slot)*3ULL*E;
        if(data[j+8]<256)for(int k=0;k<3;k++)
            ck(cudaMemcpy(base+k*E,src[k]+expert*E,E,cudaMemcpyHostToDevice));
        g.p[j]=base;u.p[j]=base+E;down.p[j]=base+2*E;
    }
    gemv<Q4_K,144,true><<<dim3(128,8),128>>>(nullptr,x,a,D,512,g);
    gemv<Q4_K,144,true><<<dim3(128,8),128>>>(nullptr,x,b,D,512,u);
    mm(w("ffn_gate_shexp"),x,a+4096);mm(w("ffn_up_shexp"),x,b+4096);
    swig<<<18,256>>>(a,b);
    gemv<Q4_K,144,true><<<dim3(512,8),128>>>(nullptr,b,c,512,D,down);
    mm(w("ffn_down_shexp"),b+4096,c+8*D);
    reduce_ffn<<<8,256>>>(c,coeff,out);
    combine<<<32,256>>>(res,out,lo+256);
}
__global__ void best(float *v,U *id){
    __shared__ U picks[256];
    int i=threadIdx.x;U j=i;
    for(U k=i+256;k<248320;k+=256)if(v[k]>v[j])j=k;
    picks[i]=j;__syncthreads();
    if(!i){for(int k=1;k<256;k++)if(v[picks[k]]>v[j])j=picks[k];*id=isfinite(v[j])?j:0xffffffffu;}
}
static void setup(const char *path,U width){
    if(width<8||width>256)throw std::runtime_error("bad number of expert slots");
    slots=width;
    load_weights(path);
    loaded=alloc<B>(40ULL*slots*3*E);
    for(auto pp:{&res,&xn,&lo,&gates,&x,&a,&b,&c,&d,&out,&scores,&coeff})*pp=alloc<float>(32768);
    hist=alloc<float>(40*8192*3);phist=alloc<float>(8192*9);
    state=alloc<float>(40*4096*128);kv=alloc<float>(10*N*1024);
    logits=alloc<float>(248320);idx=alloc<U>(8);ple=alloc<B>(16*72);
}
static void pick(U *data){
    best<<<1,256>>>(logits,idx);ck(cudaMemcpy(data,idx,4,cudaMemcpyDeviceToHost));
    if(*data>=248320)throw std::runtime_error("nonfinite logits");
}
extern "C" __declspec(dllexport) int q4_run(U op,U arg,U pos,const char *path,U *data,char *err,size_t cap){
    try{
        switch(op){
        case 0:setup(path,arg);break;
        case 1:
            prev1=prev2=248044;
            ck(cudaMemset(hist,0,40*8192*3*4));ck(cudaMemset(phist,0,8192*9*4));
            ck(cudaMemset(state,0,40*4096*128*4));ck(cudaDeviceSynchronize());break;
        case 2:start_token(arg,pos);break;
        case 3:route(arg,pos,data);break;
        case 4:experts(arg,data);break;
        case 5:
            prefix="";hc("output_hc",false);mm(w("output"),x,logits);
            pick(data);break;
        case 6:{
            const float banned=-FLT_MAX;
            if(arg>=248320)throw std::runtime_error("token out of range");
            ck(cudaMemcpy(logits+arg,&banned,sizeof banned,cudaMemcpyHostToDevice));
            pick(data);break;
        }
        default:throw std::runtime_error("invalid operation");
        }
        ck(cudaGetLastError());return 0;
    }catch(const std::exception &e){snprintf(err,cap,"Qwen4 CUDA: %s",e.what());return -1;}
}
